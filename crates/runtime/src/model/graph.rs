//! A whole position on the device: the graph of `forward.rs`, encoded as
//! one batch of kernel runs that never returns to the processor in
//! between.
//!
//! This file computes nothing. It lays out where each intermediate vector
//! lives in the position's working memory and says which kernel fills it
//! from which others, in the order `forward.rs` computes them; the two
//! files are meant to be read side by side. The processor path stays the
//! definition, and this one is held to it by running both.
//!
//! What lives on the device between positions is a sequence's keys and
//! values, as halves like the reference keeps them, and its convolution
//! history.

use llisp_engine::Result;

use super::{Dense, Experts, Layer, Loop, Model, accel::Accel};
use crate::{
    gpu::{Batch, Floats, Grid, Slots},
    quant::Format,
};

/// An input that is not there, as the kernels spell it.
const NONE: u32 = u32::MAX;
const MIX_EPS: f32 = 1e-6;

/// Positions a sequence's caches start with room for.
const FIRST_CAPACITY: usize = 1024;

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
    layers: Vec<LayerConsts>,
    output_res_query: u32,
    output_norm: u32,
}

/// What a sequence keeps on the device.
pub(crate) struct DevState {
    /// Working memory for one position.
    m: Floats,
    /// Convolution history: per slot, per channel, three floats.
    hist: Floats,
    /// Attention's scratch: a float per head and cached position.
    scores: Floats,
    /// Keys and values per slot, `kv` halves per position.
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
        if !ready || model.hp.n_expert_used > 8 || model.hp.head_dim > 128 {
            return Ok(None);
        }
        let mut c: Vec<f32> = Vec::new();
        let mut put = |values: &[f32]| -> u32 {
            let at = c.len() as u32;
            c.extend_from_slice(values);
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
                    attn_res_query: layer.attn_res_query.as_deref().map(&mut put),
                    ffn_res_query: put(&layer.ffn_res_query),
                    ffn_norm: put(&layer.ffn_norm),
                    sink: put(&layer.sink.w),
                    conv_proj: layer
                        .conv_proj
                        .as_ref()
                        .map(|[k, v]| [put(&k.w), put(&v.w)]),
                    router: put(&layer.router.w),
                    probs_b: layer.probs_b.as_deref().map_or(none, &mut put),
                    gate_up_scale: layer.gate_up.scale.as_deref().map_or(ones, &mut put),
                    down_scale: layer.down.scale.as_deref().map_or(ones, &mut put),
                    looped: layer.looped.as_ref().map(|looped: &Loop| LoopConsts {
                        msg_query: put(&looped.msg_query),
                        down: std::array::from_fn(|i| put(&looped.down[i].w)),
                        gain: std::array::from_fn(|i| put(&looped.gain[i].w)),
                        forget: std::array::from_fn(|i| put(&looped.forget[i].w)),
                    }),
                }
            })
            .collect();
        let output_res_query = put(&model.output_res_query);
        let output_norm = put(&model.output_norm);
        let mut constants = accel.gpu.floats(c.len())?;
        constants.set(&c);
        Ok(Some(Graph {
            c: constants,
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
        Ok(DevState {
            // A layer visit takes well under 200,000 floats of working memory.
            m: accel.gpu.floats(hp.slots() * 200_000 + 4 * hp.n_embd)?,
            hist: accel
                .gpu
                .floats(hp.slots() * hp.conv_channels() * (hp.n_conv - 1))?,
            scores: accel.gpu.floats(FIRST_CAPACITY * hp.n_head)?,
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

    /// Room for position `pos` in every cache.
    fn reserve(&mut self, accel: &Accel, pos: usize, kv: usize, heads: usize) -> Result<()> {
        if pos < self.capacity {
            return Ok(());
        }
        let capacity = self.capacity * 2;
        for cache in self.k.iter_mut().chain(&mut self.v) {
            let mut larger = accel.gpu.floats(capacity * kv / 2)?;
            larger.set(cache.get());
            *cache = larger;
        }
        self.scores = accel.gpu.floats(capacity * heads)?;
        self.capacity = capacity;
        Ok(())
    }
}

/// One position being encoded.
struct Encoder<'a> {
    model: &'a Model,
    graph: &'a Graph,
    batch: Batch<'a>,
    m: &'a Floats,
    hist: &'a Floats,
    scores: &'a Floats,
    k: &'a [Floats],
    v: &'a [Floats],
    zero: &'a Floats,
    one: &'a Floats,
    /// The next free float of the working memory.
    next: u32,
    pos: usize,
    probes: Option<Vec<Probe>>,
}

fn words(float: f32) -> u32 {
    float.to_bits()
}

impl<'a> Encoder<'a> {
    fn alloc(&mut self, len: usize) -> u32 {
        let at = self.next;
        self.next += len as u32;
        assert!(
            self.next as usize <= self.m.len(),
            "the working memory is full"
        );
        at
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
        self.batch
            .graph(kernel, self.m, &graph.c, extra, params, grid);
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
    /// another. `blocks` are normalized already; `cur` is not.
    fn mix(&mut self, blocks: &[u32], cur: u32, query: u32, queries: usize) -> u32 {
        let e = self.model.hp.n_embd;
        let current = self.norm(cur, 1, e, false, MIX_EPS, NONE, NONE);
        let dst = self.alloc(queries * e);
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
        ];
        assert!(
            blocks.len() < 8,
            "more residual blocks than the kernel holds"
        );
        // The reference's order: newest block first, the current state last.
        for (place, block) in params[5..].iter_mut().zip(blocks.iter().rev()) {
            *place = *block;
        }
        params[5 + blocks.len()] = current;
        let wide = Grid::Wide {
            groups: queries,
            threads: 256,
        };
        self.run("depth_mix", [None, None], &params, wide);
        dst
    }

    /// `W x` with `W` among the constants, as plain floats.
    fn small(&mut self, weight: u32, rows: usize, cols: usize, x: u32) -> u32 {
        let y = self.alloc(rows);
        let plain = self.plain();
        let graph = self.graph;
        self.batch
            .products(
                Format::F32,
                (&graph.c, weight as usize * 4),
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

    fn plain(&self) -> Slots<'a> {
        Slots {
            count: 1,
            x_stride: 0,
            expert_bytes: 0,
            experts: 1,
            ids: (self.zero, 0),
            scales: (self.one, 0),
        }
    }

    /// `W x` with one of the large matrices.
    fn large(&mut self, dense: &Dense, x: u32) -> u32 {
        let y = self.alloc(dense.rows);
        let dev = dense.dev.as_ref().expect("checked when the graph was made");
        let plain = self.plain();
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
        let pair = self.alloc(2 * e);
        self.norm_into(cur, pair, 1, e, false, MIX_EPS, NONE, NONE);
        self.norm_into(message, pair + e as u32, 1, e, false, MIX_EPS, NONE, NONE);
        let g = self.small(looped.down[which], rank, 2 * e, pair);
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
        ];
        self.run("control", [None, None], &params, Grid::Threads(e));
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
    ) -> u32 {
        let model = self.model;
        let hp = &model.hp;
        let dst = self.alloc(channels);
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
        ];
        let hist = self.hist;
        self.run("conv", [Some(hist), None], &params, Grid::Threads(channels));
        dst
    }

    /// The mixture of experts for the normalized input `x`.
    fn experts(&mut self, layer: &Layer, consts: &LayerConsts, x: u32, slot: usize) -> u32 {
        let model = self.model;
        let hp = &model.hp;
        let (e, n_ff, used) = (hp.n_embd, hp.n_ff_exp, hp.n_expert_used);
        let logits = self.small(consts.router, hp.n_expert, e, x);
        self.probe("ffn_moe_logits", slot as i32, logits, hp.n_expert);
        let ids = self.alloc(used);
        let weights = self.alloc(used);
        let params = [
            hp.n_expert as u32,
            used as u32,
            logits,
            consts.probs_b,
            ids,
            weights,
            words(hp.expert_scale),
        ];
        let wide = Grid::Wide {
            groups: 1,
            threads: hp.n_expert.next_multiple_of(32),
        };
        self.run("topk", [None, None], &params, wide);

        let gate_up = self.alloc(used * 2 * n_ff);
        self.chosen(&layer.gate_up, consts.gate_up_scale, ids, (x, 0), gate_up);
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
        self.chosen(&layer.down, consts.down_scale, ids, (hidden, n_ff), down);
        let out = self.alloc(e);
        let params = [used as u32, e as u32, down, weights, out];
        self.run("weighted_sum_at", [None, None], &params, Grid::Threads(e));
        self.probe("ffn_moe_out", slot as i32, out, e);
        out
    }

    /// One expert tensor applied for each chosen expert.
    fn chosen(&mut self, experts: &Experts, scale: u32, ids: u32, x: (u32, usize), y: u32) {
        let model = self.model;
        let hp = &model.hp;
        let dev = experts
            .dev
            .as_ref()
            .expect("checked when the graph was made");
        let graph = self.graph;
        let slots = Slots {
            count: hp.n_expert_used,
            x_stride: x.1,
            expert_bytes: experts.format.expert_bytes(experts.cols, experts.rows),
            experts: hp.n_expert,
            ids: (self.m, ids as usize),
            scales: (&graph.c, scale as usize),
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
                &slots,
            )
            .expect("a product with the chosen experts");
    }

    /// One layer visit: `forward.rs`'s `layer`, step for step.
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
                let mixed = self.mix(blocks, cur, query, 3);
                [mixed, mixed + e32, mixed + 2 * e32]
            }
            Some(query) => {
                let mixed = self.mix(blocks, cur, query, 1);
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
        let k = self.conv(k_pre, kv, consts.k_conv, taps.map(|t| t.0), slot, 0, NONE);
        let v = self.conv(v_pre, kv, consts.v_conv, taps.map(|t| t.1), slot, kv, NONE);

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
            (self.pos as f32 + 1.0) <= hp.log_scale_floor,
            "position past the log-scale floor"
        );
        let sinks = self.small(consts.sink, hp.n_head, e, q_in);
        self.probe("Qcur", label, q, hp.q_width());
        self.probe("Kcur", label, k, kv);
        self.probe("Vcur", label, v, kv);
        self.probe("Rcur", label, r, hp.n_rel * hp.n_head);

        // This position joins the cache before it is attended to.
        let (all_keys, all_values) = (self.k, self.v);
        let (keys, values) = (&all_keys[slot], &all_values[slot]);
        let params = [kv as u32, k, v, self.pos as u32];
        self.run(
            "store_kv",
            [Some(keys), Some(values)],
            &params,
            Grid::Threads(kv),
        );
        let oldest = if layer.full {
            0
        } else {
            (self.pos + 1).saturating_sub(hp.window)
        };
        let attended = self.alloc(hp.q_width());
        let params = [
            d as u32,
            hp.n_rel as u32,
            hp.extent as u32,
            kv as u32,
            (hp.n_head / hp.n_head_kv) as u32,
            hp.n_head as u32,
            self.pos as u32,
            oldest as u32,
            q,
            r,
            sinks,
            gate,
            consts.rel_bias,
            attended,
            words(1.0 / (d as f32).sqrt()),
        ];
        let scores = self.scores;
        let in_view = self.pos - oldest + 1;
        let per_position = Grid::Plane {
            width: in_view,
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
        let per_value = Grid::Plane {
            width: d,
            height: hp.n_head,
        };
        self.run(
            "attend_values",
            [Some(values), Some(scores)],
            &params,
            per_value,
        );
        let projected = self.large(&layer.wo, attended);

        // The first layer of a block starts a new residual stream, and
        // the one that ends here joins the blocks.
        let starts = ip.is_multiple_of(hp.block);
        let add = if starts { NONE } else { cur };
        let ffn_inp = self.conv(projected, e, consts.attn_post_conv, None, slot, 2 * kv, add);
        if starts {
            let block = self.norm(cur, 1, e, false, MIX_EPS, NONE, NONE);
            blocks.push(block);
        }
        self.probe("ffn_inp", label, ffn_inp, e);

        let mut x = self.mix(blocks, ffn_inp, consts.ffn_res_query, 1);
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
        );
        self.probe("l_out", label, out, e);
        out
    }
}

impl Model {
    /// One position on the device. `embedding` is what enters: a token's
    /// normalized embedding or an image's. Returns the final hidden state.
    pub(crate) fn step_on_device(
        &self,
        graph: &Graph,
        accel: &Accel,
        state: &mut DevState,
        pos: usize,
        embedding: &[f32],
        trace: &mut Option<super::Trace>,
    ) -> Result<Vec<f32>> {
        let hp = &self.hp;
        let e = hp.n_embd;
        state.reserve(accel, pos, hp.kv_width(), hp.n_head)?;
        state.m.get_mut()[..e].copy_from_slice(embedding);
        let mut encoder = Encoder {
            model: self,
            graph,
            batch: accel.gpu.batch()?,
            m: &state.m,
            hist: &state.hist,
            scores: &state.scores,
            k: &state.k,
            v: &state.v,
            zero: accel.gpu.zero(),
            one: accel.gpu.one(),
            next: e as u32,
            pos,
            probes: trace.as_ref().map(|_| Vec::new()),
        };
        let (start, end) = (hp.loop_start, hp.loop_end);
        let mut cur = 0u32;
        let mut blocks: Vec<u32> = Vec::new();
        for il in 0..start {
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
                if pass == 0 {
                    cur = encoder.layer(ip, ip, cur, &mut blocks, None);
                    continue;
                }
                let slot = hp.n_layer + (pass - 1) * (end - start) + (ip - start);
                let looped = graph.layers[ip]
                    .looped
                    .as_ref()
                    .expect("a core layer loops");
                let messages = encoder.mix(&bank, bank_out, looped.msg_query, 4);
                cur = encoder.layer(slot, ip, cur, &mut blocks, Some(messages));
            }
        }
        for il in end..hp.n_layer {
            cur = encoder.layer(il, il, cur, &mut blocks, None);
        }
        let mixed = encoder.mix(&blocks, cur, graph.output_res_query, 1);
        let hidden = encoder.norm(mixed, 1, e, false, hp.rms_eps, NONE, graph.output_norm);
        encoder.probe("result_norm", -1, hidden, e);

        let Encoder { batch, probes, .. } = encoder;
        batch.run()?;
        let m = state.m.get();
        if let (Some(trace), Some(probes)) = (trace, probes) {
            for (name, slot, at, len) in probes {
                trace(name, slot, &m[at as usize..at as usize + len]);
            }
        }
        Ok(m[hidden as usize..hidden as usize + e].to_vec())
    }
}
