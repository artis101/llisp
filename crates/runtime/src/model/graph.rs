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

/// Whether neighbouring small steps of a layer run as one kernel where
/// the kernels have one that does what they did, in the same order: the
/// same numbers in fewer runs, each of which costs the device a few
/// microseconds however little it does. `graph.metal` and `graph.cu` have
/// the same such kernels, each written for its own device's way of adding
/// up the steps it stands for.
const MERGED: bool = true;

/// Whether a head's scores and their softmax take one run,
/// `attend_softmax`, however many cells it sees. CUDA's, one block a head,
/// is slower than the two runs it stands for once a head sees more cells
/// than the block has threads, and runs only up to that many.
const SOFTMAX_ANY_SPAN: bool = cfg!(target_os = "macos");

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

/// `NormParams` in `graph.metal`.
#[allow(clippy::too_many_arguments)]
fn norm_params(
    src: u32,
    dst: u32,
    rows: usize,
    n: usize,
    clip: bool,
    eps: f32,
    pre: u32,
    post: u32,
) -> [u32; 8] {
    [
        src,
        dst,
        rows as u32,
        n as u32,
        u32::from(clip),
        words(eps),
        pre,
        post,
    ]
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
        let params = norm_params(src, dst, rows, n, clip, eps, pre, post);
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
        let (dst, params) = self.mix_params(blocks, cur, query, queries, keep);
        let wide = Grid::Wide {
            groups: queries,
            threads: 256,
        };
        self.run("depth_mix", [None, None], &params, wide);
        dst
    }

    /// Whether `mix_plus` can stand in for the runs around a mix: for one
    /// position alone, with rows as long as `norm_wide` takes.
    fn plus(&self) -> bool {
        MERGED && self.count == 1 && self.model.hp.n_embd >= 512
    }

    /// The mix of `mix`, the `MixParams` given, in one run with what feeds
    /// it and what it feeds: the convolution `conv` whose output is its
    /// last state, the norm `block` of one of its states, and the norms
    /// `post` of its outputs, one for each query or none; see
    /// `depth_mix_plus`. Only where [`Encoder::plus`] says.
    fn mix_plus(
        &mut self,
        mix: [u32; 14],
        conv: Option<[u32; 10]>,
        block: Option<[u32; 8]>,
        post: &[[u32; 8]],
    ) {
        assert!(self.plus() && post.len() <= 3);
        let queries = mix[2] as usize;
        assert!(queries <= 3 && (queries == 1 || conv.is_none() && block.is_none()));
        let none = norm_params(NONE, NONE, 0, 0, false, 0.0, NONE, NONE);
        let mut params = mix.to_vec();
        // No channels: no convolution.
        params.extend(conv.unwrap_or([0; 10]));
        params.extend(block.unwrap_or(none));
        for q in 0..3 {
            params.extend(post.get(q).copied().unwrap_or(none));
        }
        let wide = Grid::Wide {
            groups: queries,
            threads: 256,
        };
        let hist = self.hist;
        self.run("depth_mix_plus", [Some(hist), None], &params, wide);
    }

    /// Where `mix` puts its outputs, and its `MixParams`.
    fn mix_params(
        &mut self,
        blocks: &[u32],
        cur: u32,
        query: u32,
        queries: usize,
        keep: bool,
    ) -> (u32, [u32; 14]) {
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
        (dst, params)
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
        self.controls(&[(cur, message, which)], looped)[0]
    }

    /// The loop's gates on several inputs at once, each `(cur, message,
    /// which gate)`: three of them in one run of each kernel where there
    /// are kernels for three.
    fn controls(&mut self, gates: &[(u32, u32, usize)], looped: &LoopConsts) -> Vec<u32> {
        let model = self.model;
        let hp = &model.hp;
        let (e, rank) = (hp.n_embd, hp.gate_rank);
        let graph = self.graph;
        let narrow = u32::from(graph.narrow);
        let halves = [Some(&graph.n), None];
        let three = MERGED && gates.len() == 3;
        // One position alone has the kernel find both norms itself; the
        // numbers are those of the three runs a batch takes, which read
        // each row of DOWN once for all its positions. (`norm_into` adds
        // up a row this wide as that kernel does.)
        let alone = self.count == 1 && e >= 512 && e.is_multiple_of(8);
        let mut downs: Vec<u32> = Vec::new();
        let mut parts: Vec<[u32; 9]> = Vec::new();
        for &(cur, message, which) in gates {
            let g = if alone {
                let g = self.alloc(rank);
                downs.extend([
                    e as u32,
                    rank as u32,
                    cur,
                    message,
                    looped.down[which],
                    g,
                    words(MIX_EPS),
                    self.count as u32,
                    narrow,
                ]);
                g
            } else {
                let pair = self.alloc(2 * e);
                self.norm_into(cur, pair, 1, e, false, MIX_EPS, NONE, NONE);
                self.norm_into(message, pair + e as u32, 1, e, false, MIX_EPS, NONE, NONE);
                self.gate(looped.down[which], rank, 2 * e, pair)
            };
            let dst = self.alloc(e);
            parts.push([
                e as u32,
                rank as u32,
                cur,
                message,
                g,
                looped.gain[which],
                looped.forget[which],
                dst,
                narrow,
            ]);
        }
        if three && alone {
            self.once("control_downs", halves, &downs, Grid::Groups(3 * rank));
        } else {
            for params in downs.chunks_exact(9) {
                self.once("control_down", halves, params, Grid::Groups(rank));
            }
        }
        if three {
            let params = parts.concat();
            self.run("controls", halves, &params, Grid::Threads(3 * e));
        } else {
            for params in &parts {
                self.run("control", halves, params, Grid::Threads(e));
            }
        }
        parts.iter().map(|part| part[7]).collect()
    }

    /// Runs the convolutions `parts` stand for, two side by side in one
    /// run where they can, and moves their histories on.
    fn convolve(&mut self, parts: &[[u32; 10]]) {
        let hist = self.hist;
        let channels = |part: &[u32; 10]| part[0] as usize;
        if let ([a, b], true) = (parts, MERGED) {
            let params: Vec<u32> = a.iter().chain(b).copied().collect();
            let all = Grid::Threads(channels(a) + channels(b));
            self.run("conv_pair", [Some(hist), None], &params, all);
        } else {
            for part in parts {
                let all = Grid::Threads(channels(part));
                self.run("conv", [Some(hist), None], part, all);
            }
        }
        // One position alone moves its history on in `conv` itself.
        if self.count > 1 {
            for part in parts {
                let all = Grid::Threads(channels(part));
                self.once("conv_keep", [Some(hist), None], part, all);
            }
        }
    }

    /// Where the short convolution of `src` goes, and its `ConvParams`:
    /// see [`Encoder::convolve`], which runs it and moves the slot's
    /// history on.
    #[allow(clippy::too_many_arguments)]
    fn conv_params(
        &mut self,
        src: u32,
        channels: usize,
        weight: u32,
        taps: Option<u32>,
        slot: usize,
        offset: usize,
        add: u32,
        keep: bool,
    ) -> (u32, [u32; 10]) {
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
        (dst, params)
    }

    /// The mixture of experts for the normalized input `x`, but for its
    /// last step: where its output goes, and the `SumParams` of the
    /// weighted sum that makes it.
    fn experts(
        &mut self,
        layer: &Layer,
        consts: &LayerConsts,
        x: u32,
        slot: usize,
    ) -> (u32, [u32; 5]) {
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
        (out, [used as u32, e as u32, down, weights, out])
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

    /// A layer's three attention inputs, normalized: q's, k's and v's.
    fn inputs(
        &mut self,
        layer: &Layer,
        consts: &LayerConsts,
        cur: u32,
        blocks: &[u32],
        messages: Option<u32>,
    ) -> [u32; 3] {
        let model = self.model;
        let hp = &model.hp;
        let e = hp.n_embd;
        let e32 = e as u32;
        if let (Some(query), None, true) = (consts.attn_res_query, messages, self.plus()) {
            // Outside the loop the mix's outputs are the inputs, and are
            // normalized in its run: three on a full layer, one for all
            // three on a windowed one.
            let queries = if layer.full { 3 } else { 1 };
            let (mixed, mix) = self.mix_params(blocks, cur, query, queries, false);
            let post: Vec<[u32; 8]> = (0..queries)
                .map(|j| {
                    let (src, gain) = (mixed + j as u32 * e32, consts.input_norm[j]);
                    norm_params(src, self.alloc(e), 1, e, false, hp.rms_eps, NONE, gain)
                })
                .collect();
            self.mix_plus(mix, None, None, &post);
            return std::array::from_fn(|j| post[j.min(queries - 1)][1]);
        }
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
            let gates: Vec<_> = (0..3)
                .map(|j| (inputs[j], messages + j as u32 * e32, j))
                .collect();
            let gated = self.controls(&gates, looped);
            inputs.copy_from_slice(&gated);
        }
        // A windowed layer outside the loop has one input for all three.
        let distinct = layer.full || messages.is_some();
        let mut normed = [0u32; 3];
        if distinct && MERGED && e >= 512 {
            // Three runs of `norm_wide` in one.
            let params: Vec<u32> = (0..3)
                .flat_map(|j| {
                    normed[j] = self.alloc(e);
                    let post = consts.input_norm[j];
                    norm_params(inputs[j], normed[j], 1, e, false, hp.rms_eps, NONE, post)
                })
                .collect();
            let wide = Grid::Wide {
                groups: 3,
                threads: 256,
            };
            self.run("norm_wides", [None, None], &params, wide);
        } else {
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
        }
        normed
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

        let [q_in, k_in, v_in] = self.inputs(layer, consts, cur, blocks, messages);

        let taps = consts.conv_proj.map(|[k, v]| {
            let rows = hp.n_conv * hp.n_head_kv;
            (self.small(k, rows, e, k_in), self.small(v, rows, e, v_in))
        });
        let q = self.large(&layer.wq, q_in);
        let k_pre = self.large(&layer.wk, k_in);
        let v_pre = self.large(&layer.wv, v_in);
        let r = self.large(&layer.rel, q_in);
        let gate = self.large(&layer.gate, q_in);
        // Among the other products, which it runs beside.
        let sinks = self.small(consts.sink, hp.n_head, e, q_in);
        let (k_taps, v_taps) = (taps.map(|t| t.0), taps.map(|t| t.1));
        let (k, k_params) =
            self.conv_params(k_pre, kv, consts.k_conv, k_taps, slot, 0, NONE, false);
        let (v, v_params) =
            self.conv_params(v_pre, kv, consts.v_conv, v_taps, slot, kv, NONE, false);
        self.convolve(&[k_params, v_params]);

        let (all_keys, all_values) = (self.k, self.v);
        let (keys, values) = (&all_keys[slot], &all_values[slot]);
        let heads = [
            (q, hp.n_head, d, true, hp.qk_clip, consts.q_clip),
            (k, hp.n_head_kv, d, true, hp.qk_clip, NONE),
            (v, hp.n_head_kv, d, false, hp.rms_eps, NONE),
            (r, hp.n_head, hp.n_rel, true, hp.rel_clip, consts.rel_clip),
        ];
        let normed = heads.map(|(src, rows, n, clip, eps, pre)| {
            norm_params(src, self.alloc(rows * n), rows, n, clip, eps, pre, NONE)
        });
        let [q, k, v, r] = normed.map(|part| part[1]);
        if MERGED {
            // The batch joins the cache in the same run.
            let mut params: Vec<u32> = normed.concat();
            params.extend([kv as u32, self.pos as u32, self.capacity as u32]);
            let rows = normed.iter().map(|part| part[2] as usize).sum();
            let extra = [Some(keys), Some(values)];
            self.run("head_norms", extra, &params, Grid::Groups(rows));
        } else {
            for p in normed {
                let (rows, n) = (p[2] as usize, p[3] as usize);
                let (clip, eps) = (p[4] != 0, f32::from_bits(p[5]));
                self.norm_into(p[0], p[1], rows, n, clip, eps, p[6], p[7]);
            }
            // The batch joins the cache before any of it attends.
            let params = [kv as u32, k, v, self.pos as u32, self.capacity as u32];
            let all = Grid::Threads(kv);
            self.run("store_kv", [Some(keys), Some(values)], &params, all);
        }
        // Full layers scale q and r by the logarithm of the position past
        // a floor the context never reaches, so the factor is exactly 1.
        assert!(
            ((self.pos + self.count) as f32) <= hp.log_scale_floor,
            "position past the log-scale floor"
        );
        self.probe("Qcur", label, q, hp.q_width());
        self.probe("Kcur", label, k, kv);
        self.probe("Vcur", label, v, kv);
        self.probe("Rcur", label, r, hp.n_rel * hp.n_head);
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
        let per_head = Grid::Wide {
            groups: hp.n_head,
            threads: 256,
        };
        if MERGED && (SOFTMAX_ANY_SPAN || span <= 256) {
            self.run(
                "attend_softmax",
                [Some(keys), Some(scores)],
                &params,
                per_head,
            );
        } else {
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
            self.run("attend_weights", [Some(scores), None], &params, per_head);
        }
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
        let (ffn_inp, conv) = self.conv_params(projected, e, post, None, slot, 2 * kv, add, false);
        let block = starts.then(|| {
            let block = self.keep(e);
            blocks.push(block);
            norm_params(cur, block, 1, e, false, MIX_EPS, NONE, NONE)
        });
        let looping = match (messages, &consts.looped) {
            (Some(messages), Some(looped)) => Some((messages + 3 * e32, looped)),
            _ => None,
        };
        let query = consts.ffn_res_query;
        let x = if self.plus() {
            // The convolution, the block's norm, the mix and, outside the
            // loop, its output's norm, in one run.
            let (mixed, mix) = self.mix_params(blocks, ffn_inp, query, 1, false);
            if let Some((message, looped)) = looping {
                self.mix_plus(mix, Some(conv), block, &[]);
                let x = self.control(mixed, message, looped, 3);
                self.norm(x, 1, e, false, hp.rms_eps, NONE, consts.ffn_norm)
            } else {
                let x = self.alloc(e);
                let norm = norm_params(mixed, x, 1, e, false, hp.rms_eps, NONE, consts.ffn_norm);
                self.mix_plus(mix, Some(conv), block, &[norm]);
                x
            }
        } else {
            self.convolve(&[conv]);
            if let Some(p) = block {
                self.norm_into(p[0], p[1], 1, e, false, MIX_EPS, NONE, NONE);
            }
            let mut x = self.mix(blocks, ffn_inp, query, 1, false);
            if let Some((message, looped)) = looping {
                x = self.control(x, message, looped, 3);
            }
            self.norm(x, 1, e, false, hp.rms_eps, NONE, consts.ffn_norm)
        };
        self.probe("ffn_inp", label, ffn_inp, e);
        let (moe, sum) = self.experts(layer, consts, x, slot);
        let post = consts.ffn_post_conv;
        let (out, conv) = self.conv_params(moe, e, post, None, slot, 2 * kv + e, ffn_inp, true);
        if MERGED && self.count == 1 {
            // Each value's sum, then its convolution, by one thread. A
            // batch's convolution reads its batch-mates' sums.
            let params: Vec<u32> = sum.iter().chain(&conv).copied().collect();
            let hist = self.hist;
            self.run(
                "weighted_sum_conv",
                [Some(hist), None],
                &params,
                Grid::Threads(e),
            );
        } else {
            self.run("weighted_sum_at", [None, None], &sum, Grid::Threads(e));
            self.convolve(&[conv]);
        }
        self.probe("ffn_moe_out", label, moe, e);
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
        let query = graph.output_res_query;
        let (mixed, mix) = encoder.mix_params(&blocks, cur, query, 1, true);
        let hidden = encoder.keep(e);
        let norm = norm_params(
            mixed,
            hidden,
            1,
            e,
            false,
            hp.rms_eps,
            NONE,
            graph.output_norm,
        );
        if encoder.plus() {
            encoder.mix_plus(mix, None, None, &[norm]);
        } else {
            let wide = Grid::Wide {
                groups: 1,
                threads: 256,
            };
            encoder.run("depth_mix", [None, None], &mix, wide);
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
        }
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
