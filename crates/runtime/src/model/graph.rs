//! Whole positions on the device: the graph of `forward.rs`, encoded as
//! one batch of kernel runs that never returns to the processor in
//! between.
//!
//! This file computes nothing. It lays out where each intermediate vector
//! lives in a position's working memory and says which kernel fills it
//! from which others, in the order `forward.rs` computes them; the two
//! files are meant to be read side by side. The processor path stays the
//! definition, and this one is held to it by running both.
//!
//! Several positions in a row go through the graph together, each with
//! its own working memory laid out the same way. Every kernel run then
//! covers all of them, and a weight matrix is read once for the lot: the
//! large ones as they are, the experts grouped by which positions chose
//! them. A position's numbers do not depend on how many it shares the run
//! with.
//!
//! What lives on the device between positions is a sequence's keys and
//! values, as halves like the reference keeps them, and its convolution
//! history.

use std::cell::RefCell;

use llisp_engine::Result;

use super::{Dense, Experts, Head, Layer, Loop, Model, accel::Accel};
use crate::{
    gpu::{Batch, Chosen, Floats, Grid, Shape, TILE_PAIRS},
    quant::Format,
};

/// An input that is not there, as the kernels spell it.
const NONE: u32 = u32::MAX;
const MIX_EPS: f32 = 1e-6;

/// Positions a sequence's caches start with room for.
const FIRST_CAPACITY: usize = 1024;

/// Floats one layer visit needs for what only it reads: well under this.
const SCRATCH: usize = 200_000;

/// The most positions that go through the graph together. More of them
/// share each expert's weights, and each needs its own working memory.
pub(crate) const MAX_BATCH: usize = 512;

/// From this many positions on, a batch's products go a tile at a time,
/// unless `LLISP_EXACT` asks for every sum to be added up as it is for a
/// single position: slower, and the same bits as one position at a time.
const TILED_FROM: usize = 8;

/// From this many (position, slot) pairs on, so does an expert's work.
const TILE_FROM: usize = 4;

/// Where one layer's small tensors are in the constants.
struct LayerConsts {
    q_clip: u32,
    rel_bias: u32,
    rel_clip: u32,
    k_conv: u32,
    v_conv: u32,
    attn_post_conv: u32,
    ffn_post_conv: u32,
    /// One gain on a windowed layer, three on a full one.
    input_norm: [u32; 3],
    attn_res_query: Option<u32>,
    ffn_res_query: u32,
    ffn_norm: u32,
    sink: u32,
    conv_proj: Option<[u32; 2]>,
    router: u32,
    probs_b: u32,
    gate_up_scale: u32,
    down_scale: u32,
    looped: Option<LoopConsts>,
}

struct LoopConsts {
    msg_query: u32,
    down: [u32; 4],
    gain: [u32; 4],
    forget: [u32; 4],
}

/// The model's small tensors on the device, and where each is.
pub(crate) struct Graph {
    c: Floats,
    /// The routers and the loop's gates as the top halves of their
    /// floats, two to a float of this, when `narrow`: half the memory for
    /// a position to fetch, and the same numbers. One float otherwise.
    n: Floats,
    /// Whether none of those floats has anything in its low half, as when
    /// the model was made in BF16 and its file widened them.
    narrow: bool,
    layers: Vec<LayerConsts>,
    output_res_query: u32,
    output_norm: u32,
}

/// What a sequence keeps on the device.
pub(crate) struct DevState {
    /// Working memory: `step` floats for each position of a batch.
    m: Floats,
    /// How long `m` is between batches.
    base: usize,
    step: usize,
    /// How much of a position's memory holds what later layers read.
    kept: usize,
    /// Convolution history: per slot, per channel, three floats.
    hist: Floats,
    /// Attention's scratch: a float per head and cached position.
    scores: Floats,
    /// The output head's scores for the last position, when asked for.
    logits: Floats,
    /// Keys per slot, `kv` halves per position, a position after the
    /// other; and values, as many, a value after the other: each of the
    /// `kv` has a row of `capacity` halves, one per position, so that
    /// averaging over positions reads memory in order.
    k: Vec<Floats>,
    v: Vec<Floats>,
    capacity: usize,
}

/// A named intermediate to read back: (name, slot, offset, length).
type Probe = (&'static str, i32, u32, usize);

impl Graph {
    /// Uploads the small tensors. `None` when some large tensor is not on
    /// the device, so the position could not stay there.
    pub(crate) fn new(model: &Model, accel: &Accel) -> Result<Option<Graph>> {
        let on_device = |dense: &Dense| dense.dev.is_some();
        let ready = model.layers.iter().all(|layer| {
            [
                &layer.wq,
                &layer.wk,
                &layer.wv,
                &layer.wo,
                &layer.gate,
                &layer.rel,
            ]
            .into_iter()
            .all(on_device)
                && layer.gate_up.dev.is_some()
                && layer.down.dev.is_some()
        });
        if !ready
            || model.hp.n_expert_used > 8
            || model.hp.n_expert > 256
            || model.hp.head_dim > 128
        {
            return Ok(None);
        }
        let top_halves = |dense: &Dense| dense.w.iter().all(|v| v.to_bits() & 0xffff == 0);
        let narrow = model.layers.iter().all(|layer| {
            top_halves(&layer.router)
                && layer.looped.as_ref().is_none_or(|looped| {
                    let gates = looped.down.iter().chain(&looped.gain);
                    gates.chain(&looped.forget).all(top_halves)
                })
        });
        let c: RefCell<Vec<f32>> = RefCell::default();
        let n: RefCell<Vec<u16>> = RefCell::default();
        let put = |values: &[f32]| -> u32 {
            let mut c = c.borrow_mut();
            let at = c.len() as u32;
            c.extend_from_slice(values);
            at
        };
        // Where a router or a gate goes: among the halves, counted in
        // halves, or among the constants.
        let gate = |values: &[f32]| -> u32 {
            if !narrow {
                return put(values);
            }
            let mut n = n.borrow_mut();
            let at = n.len() as u32;
            n.extend(values.iter().map(|v| (v.to_bits() >> 16) as u16));
            at
        };
        let ones = put(&vec![1.0; model.hp.n_expert]);
        let none = u32::MAX;
        let layers = model
            .layers
            .iter()
            .map(|layer| {
                let input_norm = match (&layer.attn_norm, &layer.qkv_norm) {
                    (Some(gain), _) => {
                        let at = put(gain);
                        [at, at, at]
                    }
                    (None, Some(gains)) => [put(&gains[0]), put(&gains[1]), put(&gains[2])],
                    (None, None) => unreachable!("a layer has one kind of input norm"),
                };
                LayerConsts {
                    q_clip: put(&layer.q_clip),
                    rel_bias: put(&layer.rel_bias),
                    rel_clip: put(&layer.rel_clip),
                    k_conv: put(&layer.k_conv),
                    v_conv: put(&layer.v_conv),
                    attn_post_conv: put(&layer.attn_post_conv),
                    ffn_post_conv: put(&layer.ffn_post_conv),
                    input_norm,
                    attn_res_query: layer.attn_res_query.as_deref().map(put),
                    ffn_res_query: put(&layer.ffn_res_query),
                    ffn_norm: put(&layer.ffn_norm),
                    sink: put(&layer.sink.w),
                    conv_proj: layer
                        .conv_proj
                        .as_ref()
                        .map(|[k, v]| [put(&k.w), put(&v.w)]),
                    router: gate(&layer.router.w),
                    probs_b: layer.probs_b.as_deref().map_or(none, put),
                    gate_up_scale: layer.gate_up.scale.as_deref().map_or(ones, put),
                    down_scale: layer.down.scale.as_deref().map_or(ones, put),
                    looped: layer.looped.as_ref().map(|looped: &Loop| LoopConsts {
                        msg_query: put(&looped.msg_query),
                        down: std::array::from_fn(|i| gate(&looped.down[i].w)),
                        gain: std::array::from_fn(|i| gate(&looped.gain[i].w)),
                        forget: std::array::from_fn(|i| gate(&looped.forget[i].w)),
                    }),
                }
            })
            .collect();
        let output_res_query = put(&model.output_res_query);
        let output_norm = put(&model.output_norm);
        let c = c.into_inner();
        let mut constants = accel.gpu.floats(c.len())?;
        constants.set(&c);
        // Two halves to a float, the first in its low half: the bytes of
        // the halves in order, as the kernels read them.
        let pairs: Vec<f32> = n
            .into_inner()
            .chunks(2)
            .map(|pair| {
                let high = pair.get(1).copied().unwrap_or(0);
                f32::from_bits(u32::from(pair[0]) | u32::from(high) << 16)
            })
            .collect();
        let mut halves = accel.gpu.floats(pairs.len().max(1))?;
        halves.get_mut()[..pairs.len()].copy_from_slice(&pairs);
        Ok(Some(Graph {
            c: constants,
            n: halves,
            narrow,
            layers,
            output_res_query,
            output_norm,
        }))
    }

    /// A sequence's device memory, empty.
    pub(crate) fn state(&self, model: &Model, accel: &Accel) -> Result<DevState> {
        let hp = &model.hp;
        let caches = || -> Result<Vec<Floats>> {
            (0..hp.slots())
                .map(|_| accel.gpu.floats(FIRST_CAPACITY * hp.kv_width() / 2))
                .collect()
        };
        // What outlives a layer visit: the input, every visit's output,
        // each block's start, the end.
        let kept = hp.n_embd * (3 + hp.slots() + hp.slots().div_ceil(hp.block));
        Ok(DevState {
            // One position can keep every visit's scratch, to be read back.
            m: accel.gpu.floats(kept + hp.slots() * SCRATCH)?,
            base: kept + hp.slots() * SCRATCH,
            step: kept + SCRATCH,
            kept,
            hist: accel
                .gpu
                .floats(hp.slots() * hp.conv_channels() * (hp.n_conv - 1))?,
            scores: accel.gpu.floats(FIRST_CAPACITY * hp.n_head)?,
            logits: accel.gpu.floats(hp.vocab)?,
            k: caches()?,
            v: caches()?,
            capacity: FIRST_CAPACITY,
        })
    }
}

impl DevState {
    pub(crate) fn hist(&self) -> &[f32] {
        self.hist.get()
    }

    pub(crate) fn set_hist(&mut self, hist: &[f32]) {
        self.hist.set(hist);
    }

    pub(crate) fn bytes(&self) -> usize {
        let caches: usize = self.k.iter().chain(&self.v).map(Floats::len).sum();
        4 * (self.m.len() + self.hist.len() + caches)
    }

    /// Lets go of what only a large batch needed.
    pub(crate) fn release(&mut self, accel: &Accel) -> Result<()> {
        if self.m.len() > self.base {
            self.m = accel.gpu.floats(self.base)?;
        }
        if self.scores.len() > self.capacity * MAX_BATCH {
            self.scores = accel.gpu.floats(self.capacity)?;
        }
        Ok(())
    }

    /// Room for `count` positions from `pos` on: in every cache, in the
    /// working memory and in attention's scratch.
    fn reserve(
        &mut self,
        accel: &Accel,
        pos: usize,
        count: usize,
        kv: usize,
        heads: usize,
    ) -> Result<()> {
        let mut capacity = self.capacity;
        while pos + count > capacity {
            capacity *= 2;
        }
        if capacity > self.capacity {
            for cache in &mut self.k {
                let mut larger = accel.gpu.floats(capacity * kv / 2)?;
                larger.get_mut()[..cache.len()].copy_from_slice(cache.get());
                *cache = larger;
            }
            // A value's positions lie one after another, so each of its
            // rows moves to where the longer rows put it.
            let (old, new) = (self.capacity / 2, capacity / 2);
            for cache in &mut self.v {
                let mut larger = accel.gpu.floats(capacity * kv / 2)?;
                for (to, from) in larger
                    .get_mut()
                    .chunks_exact_mut(new)
                    .zip(cache.get().chunks_exact(old))
                {
                    to[..old].copy_from_slice(from);
                }
                *cache = larger;
            }
            self.capacity = capacity;
        }
        if count * self.step > self.m.len() {
            self.m = accel.gpu.floats(count * self.step)?;
        }
        let scores = count * heads * (pos + count + 16);
        if scores > self.scores.len() {
            self.scores = accel.gpu.floats(scores.next_power_of_two())?;
        }
        Ok(())
    }
}

/// A batch of positions being encoded.
struct Encoder<'a> {
    model: &'a Model,
    graph: &'a Graph,
    batch: Batch<'a>,
    m: &'a Floats,
    hist: &'a Floats,
    scores: &'a Floats,
    k: &'a [Floats],
    v: &'a [Floats],
    /// Positions in the batch, and the floats of memory each has.
    count: usize,
    step: usize,
    /// The next free float of what later visits read, and where it ends.
    kept: u32,
    kept_end: u32,
    /// The next free float of what only this visit reads.
    scratch: u32,
    /// Whether this batch's products go a tile at a time where they can.
    tiled: bool,
    /// The experts each position of the batch chooses.
    used: usize,
    /// The batch's first position.
    pos: usize,
    /// Positions the caches have room for.
    capacity: usize,
    probes: Option<Vec<Probe>>,
}

fn words(float: f32) -> u32 {
    float.to_bits()
}

impl<'a> Encoder<'a> {
    /// Memory for something only this layer visit reads.
    fn alloc(&mut self, len: usize) -> u32 {
        let at = self.scratch;
        // On a boundary of four floats, where a kernel can read four of
        // them at once.
        self.scratch += (len as u32).next_multiple_of(4);
        // One position alone may run on into the rest of the memory, which
        // is how every visit's intermediates stay readable for a trace.
        let end = if self.count == 1 {
            self.m.len()
        } else {
            self.step
        };
        assert!(self.scratch as usize <= end, "the working memory is full");
        at
    }

    /// Memory for something later visits read.
    fn keep(&mut self, len: usize) -> u32 {
        let at = self.kept;
        self.kept += len as u32;
        assert!(self.kept <= self.kept_end, "the kept memory is full");
        at
    }

    /// Before a layer visit: what the last one alone read can be written
    /// over, unless it is to be read back.
    fn visit(&mut self) {
        if self.probes.is_none() {
            self.scratch = self.kept_end;
        }
    }

    fn probe(&mut self, name: &'static str, slot: i32, at: u32, len: usize) {
        if let Some(probes) = &mut self.probes {
            probes.push((name, slot, at, len));
        }
    }

    fn run(
        &mut self,
        kernel: &'static str,
        extra: [Option<&Floats>; 2],
        params: &[u32],
        grid: Grid,
    ) {
        let graph = self.graph;
        let spread = (self.count, self.step);
        self.batch
            .graph(kernel, self.m, &graph.c, extra, params, grid, spread);
    }

    /// A kernel that runs once for the whole batch.
    fn once(
        &mut self,
        kernel: &'static str,
        extra: [Option<&Floats>; 2],
        params: &[u32],
        grid: Grid,
    ) {
        let graph = self.graph;
        let spread = (1, self.step);
        self.batch
            .graph(kernel, self.m, &graph.c, extra, params, grid, spread);
    }

    /// Normalizes `rows` rows of `n` from `src` into `dst`.
    #[allow(clippy::too_many_arguments)]
    fn norm_into(
        &mut self,
        src: u32,
        dst: u32,
        rows: usize,
        n: usize,
        clip: bool,
        eps: f32,
        pre: u32,
        post: u32,
    ) {
        let params = [
            src,
            dst,
            rows as u32,
            n as u32,
            u32::from(clip),
            words(eps),
            pre,
            post,
        ];
        if rows == 1 && n >= 512 && pre == NONE {
            let wide = Grid::Wide {
                groups: 1,
                threads: 256,
            };
            self.run("norm_wide", [None, None], &params, wide);
        } else {
            self.run("norm_rows", [None, None], &params, Grid::Groups(rows));
        }
    }

    /// The same, into fresh memory.
    #[allow(clippy::too_many_arguments)]
    fn norm(
        &mut self,
        src: u32,
        rows: usize,
        n: usize,
        clip: bool,
        eps: f32,
        pre: u32,
        post: u32,
    ) -> u32 {
        let dst = self.alloc(rows * n);
        self.norm_into(src, dst, rows, n, clip, eps, pre, post);
        dst
    }

    /// Attention over depth: `queries` outputs of `n_embd`, one after
    /// another. `blocks` are normalized already; `cur` is not, and the
    /// kernel normalizes it.
    fn mix(&mut self, blocks: &[u32], cur: u32, query: u32, queries: usize, keep: bool) -> u32 {
        let e = self.model.hp.n_embd;
        let dst = if keep {
            self.keep(queries * e)
        } else {
            self.alloc(queries * e)
        };
        let mut params = [
            e as u32,
            (blocks.len() + 1) as u32,
            queries as u32,
            query,
            dst,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            words(MIX_EPS),
        ];
        assert!(
            blocks.len() < 8,
            "more residual blocks than the kernel holds"
        );
        // The reference's order: newest block first, the current state last.
        for (place, block) in params[5..13].iter_mut().zip(blocks.iter().rev()) {
            *place = *block;
        }
        params[5 + blocks.len()] = cur;
        let wide = Grid::Wide {
            groups: queries,
            threads: 256,
        };
        self.run("depth_mix", [None, None], &params, wide);
        dst
    }

    /// `W x` with `W` among the constants, as plain floats.
    fn small(&mut self, weight: u32, rows: usize, cols: usize, x: u32) -> u32 {
        self.constant(Format::F32, weight, rows, cols, x)
    }

    /// `W x` with a router or a gate: see [`Graph::narrow`].
    fn gate(&mut self, weight: u32, rows: usize, cols: usize, x: u32) -> u32 {
        self.constant(self.gates(), weight, rows, cols, x)
    }

    /// How the routers and the gates are kept.
    fn gates(&self) -> Format {
        if self.graph.narrow {
            Format::Bf16
        } else {
            Format::F32
        }
    }

    fn constant(&mut self, format: Format, weight: u32, rows: usize, cols: usize, x: u32) -> u32 {
        let y = self.alloc(rows);
        let plain = self.plain(format);
        let graph = self.graph;
        let (matrix, bytes) = match format {
            Format::Bf16 => (&graph.n, 2),
            _ => (&graph.c, 4),
        };
        self.batch
            .products(
                format,
                (matrix, weight as usize * bytes),
                rows,
                cols,
                1.0,
                (self.m, x as usize),
                (self.m, y as usize),
                &plain,
            )
            .expect("a product with a constant matrix");
        y
    }

    /// Every position's own input and output.
    fn plain(&self, format: Format) -> Shape<'a> {
        Shape {
            batch: self.count,
            x_step: self.step,
            y_step: self.step,
            tiled: self.tiles(format),
            row_stride: 0,
            fan: (1, 0),
            chosen: None,
        }
    }

    fn tiles(&self, format: Format) -> bool {
        self.tiled && self.batch.tiles(format)
    }

    /// `W x` with one of the large matrices.
    fn large(&mut self, dense: &Dense, x: u32) -> u32 {
        let y = self.alloc(dense.rows);
        let dev = dense.dev.as_ref().expect("checked when the graph was made");
        let plain = self.plain(dev.format);
        self.batch
            .products(
                dev.format,
                (&dev.weights, 0),
                dense.rows,
                dense.cols,
                1.0,
                (self.m, x as usize),
                (self.m, y as usize),
                &plain,
            )
            .expect("a product with a large matrix");
        y
    }

    /// The loop's gate on `cur`, given the previous pass's message.
    fn control(&mut self, cur: u32, message: u32, looped: &LoopConsts, which: usize) -> u32 {
        let model = self.model;
        let hp = &model.hp;
        let (e, rank) = (hp.n_embd, hp.gate_rank);
        // One position alone has the kernel find both norms itself; the
        // numbers are those of the three runs a batch takes, which read
        // each row of DOWN once for all its positions. (`norm_into` adds
        // up a row this wide as that kernel does.)
        let graph = self.graph;
        let narrow = u32::from(graph.narrow);
        let g = if self.count > 1 || e < 512 || !e.is_multiple_of(8) {
            let pair = self.alloc(2 * e);
            self.norm_into(cur, pair, 1, e, false, MIX_EPS, NONE, NONE);
            self.norm_into(message, pair + e as u32, 1, e, false, MIX_EPS, NONE, NONE);
            self.gate(looped.down[which], rank, 2 * e, pair)
        } else {
            let g = self.alloc(rank);
            let params = [
                e as u32,
                rank as u32,
                cur,
                message,
                looped.down[which],
                g,
                words(MIX_EPS),
                self.count as u32,
                narrow,
            ];
            let halves = [Some(&graph.n), None];
            self.once("control_down", halves, &params, Grid::Groups(rank));
            g
        };
        let dst = self.alloc(e);
        let params = [
            e as u32,
            rank as u32,
            cur,
            message,
            g,
            looped.gain[which],
            looped.forget[which],
            dst,
            narrow,
        ];
        self.run("control", [Some(&graph.n), None], &params, Grid::Threads(e));
        dst
    }

    /// The short convolution of `src`, moving the slot's history on.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        src: u32,
        channels: usize,
        weight: u32,
        taps: Option<u32>,
        slot: usize,
        offset: usize,
        add: u32,
        keep: bool,
    ) -> u32 {
        let model = self.model;
        let hp = &model.hp;
        let dst = if keep {
            self.keep(channels)
        } else {
            self.alloc(channels)
        };
        let per_head = channels / hp.n_head_kv;
        let n = if taps.is_some() { 2 } else { 1 } * hp.n_conv + 1;
        let params = [
            channels as u32,
            src,
            dst,
            weight,
            taps.unwrap_or(NONE),
            per_head as u32,
            (slot * hp.conv_channels() + offset) as u32,
            add,
            words(1.0 / (n as f32).sqrt()),
            self.count as u32,
        ];
        let hist = self.hist;
        self.run("conv", [Some(hist), None], &params, Grid::Threads(channels));
        // One position alone moves its history on in `conv` itself.
        if self.count > 1 {
            self.once(
                "conv_keep",
                [Some(hist), None],
                &params,
                Grid::Threads(channels),
            );
        }
        dst
    }

    /// The mixture of experts for the normalized input `x`.
    fn experts(&mut self, layer: &Layer, consts: &LayerConsts, x: u32, slot: usize) -> u32 {
        let model = self.model;
        let hp = &model.hp;
        let (e, n_ff, used) = (hp.n_embd, hp.n_ff_exp, self.used);
        let logits = self.gate(consts.router, hp.n_expert, e, x);
        self.probe("ffn_moe_logits", slot as i32, logits, hp.n_expert);
        let ids = self.alloc(used);
        let weights = self.alloc(used);
        // The batch's work, grouped by expert: an expert enough positions
        // chose goes a tile at a time, the others a row at a time.
        let pairs = self.count * used;
        let tiled = self.tiles(layer.gate_up.format) && self.tiles(layer.down.format);
        let tiles = if tiled {
            hp.n_expert.min(pairs / TILE_FROM) + pairs / TILE_PAIRS
        } else {
            0
        };
        let rows = hp.n_expert.min(pairs);
        let tile_table = self.alloc(1 + 3 * tiles + pairs);
        let row_table = self.alloc(1 + 3 * rows + pairs);
        // One position's experts are a job each, which `topk` can say
        // itself; a batch's are grouped by `bucket`.
        let alone = self.count == 1;
        let params = [
            hp.n_expert as u32,
            used as u32,
            logits,
            consts.probs_b,
            ids,
            weights,
            words(hp.expert_scale),
            if alone { row_table } else { NONE },
            rows as u32,
            tile_table,
        ];
        let wide = Grid::Wide {
            groups: 1,
            threads: hp.n_expert.next_multiple_of(32),
        };
        self.run("topk", [None, None], &params, wide);
        let params = [
            hp.n_expert as u32,
            used as u32,
            self.count as u32,
            ids,
            if tiled { TILE_FROM as u32 } else { NONE },
            TILE_PAIRS as u32,
            tile_table,
            tiles as u32,
            row_table,
            rows as u32,
        ];
        if !alone {
            self.once("bucket", [None, None], &params, wide);
        }
        let table = [(tile_table, tiles), (row_table, rows)];

        let gate_up = self.alloc(used * 2 * n_ff);
        self.chosen(&layer.gate_up, consts.gate_up_scale, table, (x, 0), gate_up);
        let hidden = self.alloc(used * n_ff);
        let params = [
            used as u32,
            n_ff as u32,
            gate_up,
            hidden,
            words(hp.situ_beta),
            words(hp.situ_linear_beta),
        ];
        self.run("situ_at", [None, None], &params, Grid::Threads(used * n_ff));
        let down = self.alloc(used * e);
        self.chosen(&layer.down, consts.down_scale, table, (hidden, n_ff), down);
        let out = self.alloc(e);
        let params = [used as u32, e as u32, down, weights, out];
        self.run("weighted_sum_at", [None, None], &params, Grid::Threads(e));
        self.probe("ffn_moe_out", slot as i32, out, e);
        out
    }

    /// One expert tensor applied for each expert each position chose.
    fn chosen(
        &mut self,
        experts: &Experts,
        scale: u32,
        tables: [(u32, usize); 2],
        x: (u32, usize),
        y: u32,
    ) {
        let model = self.model;
        let hp = &model.hp;
        let dev = experts
            .dev
            .as_ref()
            .expect("checked when the graph was made");
        let graph = self.graph;
        // The tiled jobs, then the others.
        for (tiled, table) in [true, false].into_iter().zip(tables) {
            let shape = Shape {
                chosen: Some(Chosen {
                    used: self.used,
                    x_stride: x.1,
                    expert_bytes: experts.format.expert_bytes(experts.cols, experts.rows),
                    experts: hp.n_expert,
                    table: (self.m, table.0 as usize, table.1),
                    scales: (&graph.c, scale as usize),
                }),
                tiled,
                ..self.plain(experts.format)
            };
            self.batch
                .products(
                    experts.format,
                    (&dev.weights, 0),
                    experts.rows,
                    experts.cols,
                    1.0,
                    (self.m, x.0 as usize),
                    (self.m, y as usize),
                    &shape,
                )
                .expect("a product with the chosen experts");
        }
    }

    /// One layer visit: `forward.rs`'s `layer`, step for step. What the
    /// visit before it alone read is written over: see `visit`.
    fn layer(
        &mut self,
        slot: usize,
        ip: usize,
        cur: u32,
        blocks: &mut Vec<u32>,
        messages: Option<u32>,
    ) -> u32 {
        let model = self.model;
        let graph = self.graph;
        let hp = &model.hp;
        let layer = &model.layers[ip];
        let consts = &graph.layers[ip];
        let (e, d, kv) = (hp.n_embd, hp.head_dim, hp.kv_width());
        let label = slot as i32;
        let e32 = e as u32;

        // Attention inputs, mixed over depth, then the loop's messages.
        let mut inputs = match consts.attn_res_query {
            Some(query) if layer.full => {
                let mixed = self.mix(blocks, cur, query, 3, false);
                [mixed, mixed + e32, mixed + 2 * e32]
            }
            Some(query) => {
                let mixed = self.mix(blocks, cur, query, 1, false);
                [mixed; 3]
            }
            None => [cur; 3],
        };
        if let (Some(messages), Some(looped)) = (messages, &consts.looped) {
            for (j, input) in inputs.iter_mut().enumerate() {
                *input = self.control(*input, messages + j as u32 * e32, looped, j);
            }
        }
        // A windowed layer outside the loop has one input for all three.
        let distinct = layer.full || messages.is_some();
        let mut normed = [0u32; 3];
        for j in 0..3 {
            normed[j] = if j > 0 && !distinct {
                normed[0]
            } else {
                self.norm(
                    inputs[j],
                    1,
                    e,
                    false,
                    hp.rms_eps,
                    NONE,
                    consts.input_norm[j],
                )
            };
        }
        let [q_in, k_in, v_in] = normed;

        let taps = consts.conv_proj.map(|[k, v]| {
            let rows = hp.n_conv * hp.n_head_kv;
            (self.small(k, rows, e, k_in), self.small(v, rows, e, v_in))
        });
        let q = self.large(&layer.wq, q_in);
        let k_pre = self.large(&layer.wk, k_in);
        let v_pre = self.large(&layer.wv, v_in);
        let r = self.large(&layer.rel, q_in);
        let gate = self.large(&layer.gate, q_in);
        let (k_taps, v_taps) = (taps.map(|t| t.0), taps.map(|t| t.1));
        let k = self.conv(k_pre, kv, consts.k_conv, k_taps, slot, 0, NONE, false);
        let v = self.conv(v_pre, kv, consts.v_conv, v_taps, slot, kv, NONE, false);

        let q = self.norm(q, hp.n_head, d, true, hp.qk_clip, consts.q_clip, NONE);
        let k = self.norm(k, hp.n_head_kv, d, true, hp.qk_clip, NONE, NONE);
        let v = self.norm(v, hp.n_head_kv, d, false, hp.rms_eps, NONE, NONE);
        let r = self.norm(
            r,
            hp.n_head,
            hp.n_rel,
            true,
            hp.rel_clip,
            consts.rel_clip,
            NONE,
        );
        // Full layers scale q and r by the logarithm of the position past
        // a floor the context never reaches, so the factor is exactly 1.
        assert!(
            ((self.pos + self.count) as f32) <= hp.log_scale_floor,
            "position past the log-scale floor"
        );
        let sinks = self.small(consts.sink, hp.n_head, e, q_in);
        self.probe("Qcur", label, q, hp.q_width());
        self.probe("Kcur", label, k, kv);
        self.probe("Vcur", label, v, kv);
        self.probe("Rcur", label, r, hp.n_rel * hp.n_head);

        // The batch joins the cache before any of it attends.
        let (all_keys, all_values) = (self.k, self.v);
        let (keys, values) = (&all_keys[slot], &all_values[slot]);
        let params = [kv as u32, k, v, self.pos as u32, self.capacity as u32];
        self.run(
            "store_kv",
            [Some(keys), Some(values)],
            &params,
            Grid::Threads(kv),
        );
        // The scratch has a float for each cached position from `base`
        // on: where the batch's first position starts to see, moved back
        // to a multiple of sixteen, as far as its last position, and on
        // to a multiple of sixteen, which is what the tiles take.
        let last = self.pos + self.count - 1;
        let first = if layer.full {
            0
        } else {
            (self.pos + 1).saturating_sub(hp.window)
        };
        let base = first / 16 * 16;
        let span = (last + 1 - base).next_multiple_of(16);
        let window = if layer.full { NONE } else { hp.window as u32 };
        let share = hp.n_head / hp.n_head_kv;
        let kq_scale = 1.0 / (d as f32).sqrt();
        let tiled = self.tiles(Format::F16);
        let attended = self.alloc(hp.q_width());
        let params = [
            d as u32,
            hp.n_rel as u32,
            hp.extent as u32,
            kv as u32,
            share as u32,
            hp.n_head as u32,
            self.pos as u32,
            window,
            q,
            r,
            sinks,
            gate,
            consts.rel_bias,
            attended,
            words(kq_scale),
            span as u32,
            self.capacity as u32,
            base as u32,
            u32::from(!tiled),
        ];
        let scores = self.scores;
        // A cached head's keys are a matrix inside the cache, a row a
        // position; the heads that share it are its inputs.
        let count = self.count;
        let fanned = move |x_step, y_step, row_stride, fan| Shape {
            batch: count,
            x_step,
            y_step,
            tiled: true,
            row_stride,
            fan,
            chosen: None,
        };
        if tiled {
            let shape = fanned(self.step, hp.n_head * span, kv * 2, (share, d));
            for head in 0..hp.n_head_kv {
                self.batch
                    .products(
                        Format::F16,
                        (keys, (base * kv + head * d) * 2),
                        span,
                        d,
                        kq_scale,
                        (self.m, q as usize + head * share * d),
                        (scores, head * share * span),
                        &shape,
                    )
                    .expect("queries with the cached keys");
            }
        }
        let per_position = Grid::Plane {
            width: span,
            height: hp.n_head,
        };
        self.run(
            "attend_scores",
            [Some(keys), Some(scores)],
            &params,
            per_position,
        );
        let per_head = Grid::Wide {
            groups: hp.n_head,
            threads: 256,
        };
        self.run("attend_weights", [Some(scores), None], &params, per_head);
        if tiled {
            // A cached head's values are a matrix with a row a value and
            // a column a position; the weights are its inputs.
            let shape = fanned(
                hp.n_head * span,
                self.step,
                self.capacity * 2,
                (share, span),
            );
            for head in 0..hp.n_head_kv {
                self.batch
                    .products(
                        Format::F16,
                        (values, (head * d * self.capacity + base) * 2),
                        d,
                        span,
                        1.0,
                        (scores, head * share * span),
                        (self.m, attended as usize + head * share * d),
                        &shape,
                    )
                    .expect("weights with the cached values");
            }
            self.run(
                "attend_gate",
                [None, None],
                &params,
                Grid::Threads(hp.q_width()),
            );
        } else {
            let per_value = Grid::Groups(d * hp.n_head);
            self.run(
                "attend_values",
                [Some(values), Some(scores)],
                &params,
                per_value,
            );
        }
        let projected = self.large(&layer.wo, attended);

        // The first layer of a block starts a new residual stream, and
        // the one that ends here joins the blocks.
        let starts = ip.is_multiple_of(hp.block);
        let add = if starts { NONE } else { cur };
        let post = consts.attn_post_conv;
        let ffn_inp = self.conv(projected, e, post, None, slot, 2 * kv, add, false);
        if starts {
            let block = self.keep(e);
            self.norm_into(cur, block, 1, e, false, MIX_EPS, NONE, NONE);
            blocks.push(block);
        }
        self.probe("ffn_inp", label, ffn_inp, e);

        let mut x = self.mix(blocks, ffn_inp, consts.ffn_res_query, 1, false);
        if let (Some(messages), Some(looped)) = (messages, &consts.looped) {
            x = self.control(x, messages + 3 * e32, looped, 3);
        }
        let x = self.norm(x, 1, e, false, hp.rms_eps, NONE, consts.ffn_norm);
        let moe = self.experts(layer, consts, x, slot);
        let out = self.conv(
            moe,
            e,
            consts.ffn_post_conv,
            None,
            slot,
            2 * kv + e,
            ffn_inp,
            true,
        );
        self.probe("l_out", label, out, e);
        out
    }
}

impl Model {
    /// A batch of positions on the device, the first at `pos`.
    /// `embeddings` is what enters, `n_embd` floats for each: a token's
    /// normalized embedding or an image's; each chooses `used` experts.
    /// Returns the last position's final hidden state and the next-token
    /// scores `head` asks for, computed in the same run. With `exact`, a
    /// batch of any size adds up every sum as one position alone does
    /// (see [`TILED_FROM`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_on_device(
        &self,
        graph: &Graph,
        accel: &Accel,
        state: &mut DevState,
        pos: usize,
        embeddings: &[f32],
        used: usize,
        head: Head,
        exact: bool,
        trace: &mut Option<super::Trace>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let hp = &self.hp;
        let e = hp.n_embd;
        let count = embeddings.len() / e;
        assert!(count >= 1 && embeddings.len() == count * e);
        assert!(trace.is_none() || count == 1, "a trace is of one position");
        assert!((1..=hp.n_expert_used).contains(&used));
        state.reserve(accel, pos, count, hp.kv_width(), hp.n_head)?;
        let step = state.step;
        for (b, embedding) in embeddings.chunks_exact(e).enumerate() {
            state.m.get_mut()[b * step..b * step + e].copy_from_slice(embedding);
        }
        // Half precision where the device was opened with it (`LLISP_HALF`).
        let mut batch = accel.gpu.batch()?;
        batch.half(true);
        let mut encoder = Encoder {
            model: self,
            graph,
            batch,
            m: &state.m,
            hist: &state.hist,
            scores: &state.scores,
            k: &state.k,
            v: &state.v,
            count,
            step,
            kept: e as u32,
            kept_end: state.kept as u32,
            scratch: state.kept as u32,
            tiled: count >= TILED_FROM && !exact && std::env::var_os("LLISP_EXACT").is_none(),
            used,
            pos,
            capacity: state.capacity,
            probes: trace.as_ref().map(|_| Vec::new()),
        };
        let (start, end) = (hp.loop_start, hp.loop_end);
        let mut cur = 0u32;
        let mut blocks: Vec<u32> = Vec::new();
        for il in 0..start {
            encoder.visit();
            cur = encoder.layer(il, il, cur, &mut blocks, None);
        }
        // Every pass over the core starts again from here; see
        // `forward.rs`.
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        for pass in 0..hp.loop_count {
            let mut bank: Vec<u32> = Vec::new();
            let mut bank_out = 0;
            if pass > 0 {
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            for ip in start..end {
                encoder.visit();
                if pass == 0 {
                    cur = encoder.layer(ip, ip, cur, &mut blocks, None);
                    continue;
                }
                let slot = hp.n_layer + (pass - 1) * (end - start) + (ip - start);
                let looped = graph.layers[ip]
                    .looped
                    .as_ref()
                    .expect("a core layer loops");
                let messages = encoder.mix(&bank, bank_out, looped.msg_query, 4, false);
                cur = encoder.layer(slot, ip, cur, &mut blocks, Some(messages));
            }
        }
        for il in end..hp.n_layer {
            encoder.visit();
            cur = encoder.layer(il, il, cur, &mut blocks, None);
        }
        encoder.visit();
        let mixed = encoder.mix(&blocks, cur, graph.output_res_query, 1, true);
        let hidden = encoder.keep(e);
        encoder.norm_into(
            mixed,
            hidden,
            1,
            e,
            false,
            hp.rms_eps,
            NONE,
            graph.output_norm,
        );
        encoder.probe("result_norm", -1, hidden, e);

        let Encoder {
            mut batch, probes, ..
        } = encoder;
        let last = (count - 1) * step + hidden as usize;
        let (rows, cols) = (self.output.rows, self.output.cols);
        // How many scores the run leaves at the start of `state.logits`,
        // and the rows to pick out of them when the head ran whole.
        let mut scored: Option<(usize, Option<&[u32]>)> = None;
        if let (Some(dev), false) = (self.output.dev.as_ref(), matches!(head, Head::Skip)) {
            let x = (&state.m, last);
            let picked = match head {
                Head::Rows(ids)
                    if head_rows(&mut batch, dev, rows, cols, ids, x, &state.logits) =>
                {
                    scored = Some((ids.len(), None));
                    true
                }
                _ => false,
            };
            if !picked {
                let whole = (&state.logits, 0);
                batch.matvec(dev.format, &dev.weights, 0, rows, cols, 1.0, x, whole)?;
                let gather = match head {
                    Head::Rows(ids) => Some(ids),
                    _ => None,
                };
                scored = Some((rows, gather));
            }
            let n = scored.map_or(0, |(n, _)| n);
            if hp.softcap != 0.0 && n > 0 {
                let params = [n as u32, words(hp.softcap)];
                let scores = [Some(&state.logits), None];
                let all = Grid::Threads(n);
                batch.graph("softcap", &state.m, &graph.c, scores, &params, all, (1, 0));
            }
        }
        batch.run()?;
        let m = state.m.get();
        if let (Some(trace), Some(probes)) = (trace, probes) {
            for (name, slot, at, len) in probes {
                trace(name, slot, &m[at as usize..at as usize + len]);
            }
        }
        let logits = scored.map(|(n, gather)| {
            let values = &state.logits.get()[..n];
            match gather {
                Some(ids) => ids.iter().map(|&id| values[id as usize]).collect(),
                None => values.to_vec(),
            }
        });
        Ok((m[last..last + e].to_vec(), logits))
    }
}

/// Encodes the output head's rows `ids` only, row `ids[i]`'s score into
/// `y[i]`: the matvec kernel run on those rows, a dispatch for each run of
/// consecutive ids. A row's threadgroup reads nothing but its own row and
/// `x`, so each score is the one the whole head gives, bit for bit. False
/// when the kernel refuses the rows (weights it cannot start at a row);
/// what was encoded then is written over by the whole head after it.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn head_rows(
    batch: &mut crate::gpu::Batch<'_>,
    head: &super::accel::DevMatrix,
    rows: usize,
    cols: usize,
    ids: &[u32],
    x: (&Floats, usize),
    y: &Floats,
) -> bool {
    if ids.is_empty() || ids.len() > y.len() || ids.iter().any(|&id| id as usize >= rows) {
        return false;
    }
    let row_bytes = head.format.row_bytes(cols);
    let mut at = 0;
    while at < ids.len() {
        let first = ids[at];
        let mut run = 1;
        while at + run < ids.len() && ids[at + run] == first + run as u32 {
            run += 1;
        }
        let start = first as usize * row_bytes;
        let out = (y, at);
        if batch
            .matvec(head.format, &head.weights, start, run, cols, 1.0, x, out)
            .is_err()
        {
            return false;
        }
        at += run;
    }
    true
}

/// NotImplemented on CUDA: no gathered head there yet. The whole head runs
/// and the rows are picked out of it on the processor, which gives the
/// same numbers and saves nothing.
#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn head_rows(
    _batch: &mut crate::gpu::Batch<'_>,
    _head: &super::accel::DevMatrix,
    _rows: usize,
    _cols: usize,
    _ids: &[u32],
    _x: (&Floats, usize),
    _y: &Floats,
) -> bool {
    false
}
