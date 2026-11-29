//! One position through the graph. Every function here is a few lines of
//! arithmetic that can be held against the reference's graph builder; the
//! names it gives its tensors (`Qcur`, `attn_out`, `l_out`, ...) are the
//! names a [`Trace`] reports, so a recording of the reference can be
//! compared stage by stage.

use super::{Dense, Experts, Layer, Loop, Model, graph::DevState};
use crate::quant;

/// What enters at a position.
#[derive(Debug, Clone, Copy)]
pub enum Input<'a> {
    Token(u32),
    /// A ready embedding, such as one an image projector produced. It is
    /// used as it is: only token embeddings are normalized.
    Embedding(&'a [f32]),
}

/// The next-token scores a run of positions ends with.
#[derive(Debug, Clone, Copy)]
pub enum Head<'a> {
    /// None.
    Skip,
    /// One per vocabulary entry, as [`Model::step_scored`] gives them.
    All,
    /// The scores of these tokens only, in this order: for each, the
    /// number [`Head::All`] gives it.
    Rows(&'a [u32]),
}

/// Whether a position is one of an image's.
fn is_image(input: &Input) -> bool {
    matches!(input, Input::Embedding(_))
}

/// Receives named intermediate values: the name the reference gives the
/// tensor, the cache slot (or -1), and the values for this position.
pub type Trace<'a> = &'a mut dyn FnMut(&str, i32, &[f32]);

/// The history one cache slot keeps.
#[derive(Debug, Clone)]
struct Slot {
    /// Convolution inputs of the last three positions:
    /// `[channel][3]`, oldest first.
    hist: Vec<f32>,
    /// Keys and values of the positions `first..first + len`, one
    /// `kv_width` run per position.
    k: Vec<f32>,
    v: Vec<f32>,
    first: usize,
    /// Keys and values of the positions from 0, kept apart once `k` and
    /// `v` have let go of them: the pinned head of the sequence.
    head_k: Vec<f32>,
    head_v: Vec<f32>,
}

impl Slot {
    /// Where position `p` is: its keys and values, one `kv` run each.
    fn at(&self, p: usize, kv: usize) -> (&[f32], &[f32]) {
        if p >= self.first {
            let at = (p - self.first) * kv;
            (&self.k[at..at + kv], &self.v[at..at + kv])
        } else {
            let at = p * kv;
            (&self.head_k[at..at + kv], &self.head_v[at..at + kv])
        }
    }

    /// How many positions from 0 the head holds.
    fn head_len(&self, kv: usize) -> usize {
        self.head_k.len() / kv
    }
}

/// Everything a sequence carries from one position to the next.
pub struct State {
    /// The sequence's memory on the device, when the model's positions
    /// run there; then `slots` stay empty.
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    dev: Option<DevState>,
    /// Positions from 0 that are never let go of: see [`State::pin`].
    pinned: usize,
    pos: usize,
    slots: Vec<Slot>,
    kv: usize,
    window: usize,
}

/// A point in a sequence, with what is needed to return to it.
#[derive(Debug, Clone)]
pub struct Mark {
    pos: usize,
    hist: Vec<Vec<f32>>,
}

impl Mark {
    pub fn pos(&self) -> usize {
        self.pos
    }
}

impl State {
    pub fn new(model: &Model) -> State {
        let hp = &model.hp;
        let slot = Slot {
            hist: vec![0.0; hp.conv_channels() * (hp.n_conv - 1)],
            k: Vec::new(),
            v: Vec::new(),
            first: 0,
            head_k: Vec::new(),
            head_v: Vec::new(),
        };
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let dev = match (&model.graph, &model.accel) {
            (Some(graph), Some(accel)) => graph.state(model, accel).ok(),
            _ => None,
        };
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let dev = None;
        State {
            dev,
            pinned: 0,
            pos: 0,
            slots: vec![slot; hp.slots()],
            kv: hp.kv_width(),
            window: hp.window,
        }
    }

    /// The position the next input takes: how many have been evaluated.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// A point this sequence can be taken back to.
    pub fn mark(&self) -> Mark {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let Some(dev) = &self.dev {
            return Mark {
                pos: self.pos,
                hist: vec![dev.hist().to_vec()],
            };
        }
        Mark {
            pos: self.pos,
            hist: self.slots.iter().map(|slot| slot.hist.clone()).collect(),
        }
    }

    /// Takes the sequence back to a mark made earlier on it, forgetting
    /// every position since. False, with nothing changed, when a windowed
    /// slot has already let go of positions the mark would need.
    pub fn rewind(&mut self, mark: &Mark) -> bool {
        // On the device every position's keys and values are kept, so
        // going back is the history and the count.
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let Some(dev) = &mut self.dev {
            if mark.pos > self.pos || mark.hist.len() != 1 {
                return false;
            }
            dev.set_hist(&mark.hist[0]);
            self.pos = mark.pos;
            return true;
        }
        if mark.pos > self.pos || mark.hist.len() != self.slots.len() {
            return false;
        }
        // Keys and values only ever grow at the end, so going back is a
        // cut. The convolution history is overwritten as it goes, so it is
        // the part a mark has to carry.
        //
        // A windowed slot must still hold the window before the mark:
        // in what it kept at the end, or in the pinned head.
        let (kv, window) = (self.kv, self.window);
        let reachable = |slot: &Slot| {
            let lowest = mark.pos.saturating_sub(window - 1);
            lowest >= slot.first || slot.first.min(mark.pos) <= slot.head_len(kv)
        };
        if !self.slots.iter().all(reachable) {
            return false;
        }
        for (slot, hist) in self.slots.iter_mut().zip(&mark.hist) {
            if mark.pos >= slot.first {
                let keep = (mark.pos - slot.first) * kv;
                slot.k.truncate(keep);
                slot.v.truncate(keep);
            } else {
                // The cut is inside the head; the sequence goes on from it.
                slot.k.clear();
                slot.v.clear();
                slot.first = mark.pos;
            }
            // Whatever the head held past the cut is another sequence's.
            let head = slot.head_len(kv).min(mark.pos) * kv;
            slot.head_k.truncate(head);
            slot.head_v.truncate(head);
            slot.hist.clone_from(hist);
        }
        self.pinned = self.pinned.min(mark.pos);
        self.pos = mark.pos;
        true
    }

    /// Keeps everything evaluated so far for good: a windowed layer
    /// lets go of what falls out of its window, except these positions.
    /// For the warm prefix, which every later sequence starts with.
    pub fn pin(&mut self) {
        self.pinned = self.pos;
    }

    /// Bytes held, for the memory report.
    pub fn bytes(&self) -> usize {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let Some(dev) = &self.dev {
            return dev.bytes();
        }
        self.slots
            .iter()
            .map(|slot| {
                let kept = slot.k.capacity() + slot.v.capacity() + 2 * slot.head_k.len();
                4 * (slot.hist.len() + kept)
            })
            .sum()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    for (x, y) in a8.iter().zip(b8) {
        for lane in 0..8 {
            acc[lane] += x[lane] * y[lane];
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    for (x, y) in a_rest.iter().zip(b_rest) {
        sum += x * y;
    }
    sum
}

/// `out[r] = each(r)` for every row, spread over the machine's cores when
/// there is enough work to be worth it.
fn rows(count: usize, heavy: bool, each: impl Fn(usize) -> f32 + Sync) -> Vec<f32> {
    let mut out = vec![0.0f32; count];
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    if !heavy || threads < 2 || count < 2 * threads {
        for (row, value) in out.iter_mut().enumerate() {
            *value = each(row);
        }
        return out;
    }
    let per = count.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk, part) in out.chunks_mut(per).enumerate() {
            let each = &each;
            scope.spawn(move || {
                for (at, value) in part.iter_mut().enumerate() {
                    *value = each(chunk * per + at);
                }
            });
        }
    });
    out
}

impl Dense {
    /// `W x`, on the processor.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        assert_eq!(
            self.w.len(),
            self.rows * self.cols,
            "this matrix is on the device"
        );
        let heavy = self.rows * self.cols >= 1 << 20;
        rows(self.rows, heavy, |row| {
            dot(&self.w[row * self.cols..(row + 1) * self.cols], x)
        })
    }
}

impl Experts {
    /// The bytes of one expert's matrix.
    fn expert<'a>(&self, map: &'a [u8], expert: usize) -> &'a [u8] {
        let bytes = self.format.expert_bytes(self.cols, self.rows);
        let from = self.start + expert * bytes;
        &map[from..from + bytes]
    }

    /// `W[expert] x`, times the expert's scale where the file has one.
    fn apply(&self, map: &[u8], expert: usize, x: &[f32]) -> Vec<f32> {
        let matrix = self.expert(map, expert);
        let scale = self.scale.as_ref().map_or(1.0, |scale| scale[expert]);
        let mut out = rows(self.rows, true, |row| {
            quant::dot_row(self.format, matrix, self.cols, row, x)
        });
        if self.scale.is_some() {
            for value in &mut out {
                *value *= scale;
            }
        }
        out
    }

    /// Row `row` of expert 0, expanded.
    fn row(&self, map: &[u8], row: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.cols];
        quant::dequantize_row(self.format, self.expert(map, 0), self.cols, row, &mut out);
        out
    }
}

/// `x / sqrt(mean(x^2) + eps)`, the sum of squares kept in f64.
fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let sum: f64 = x.iter().map(|&v| f64::from(v * v)).sum();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().map(|&v| v * scale).collect()
}

/// A normalization with a learned gain per channel.
fn norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = rms_norm(x, eps);
    for (value, w) in out.iter_mut().zip(weight) {
        *value *= w;
    }
    out
}

/// Scales `x` down to an L2 norm of at most `threshold`, in place.
fn clip(x: &mut [f32], threshold: f32) {
    let sum: f64 = x.iter().map(|&v| f64::from(v * v)).sum();
    let scale = 1.0 / (sum as f32).sqrt().max(threshold);
    for value in x {
        *value = *value * scale * threshold;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The epsilon the depth mix and the loop gates use, written in the graph
/// and not read from the file.
const MIX_EPS: f32 = 1e-6;

/// Attention over depth. `blocks` are the earlier residual streams,
/// already normalized, oldest first; `cur` is the current one. Each of the
/// `queries` (one `n_embd` run each) gives a softmax-weighted average of
/// the normalized states.
fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32]) -> Vec<Vec<f32>> {
    let e = cur.len();
    let current = rms_norm(cur, MIX_EPS);
    // The reference's order: newest block first, the current state last.
    let states: Vec<&[f32]> = blocks
        .iter()
        .rev()
        .map(Vec::as_slice)
        .chain(std::iter::once(current.as_slice()))
        .collect();
    let scale = 1.0 / (e as f32).sqrt();
    queries
        .chunks_exact(e)
        .map(|query| {
            let scores: Vec<f32> = states
                .iter()
                .map(|state| dot(state, query) * scale)
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&score| (score - max).exp()).collect();
            let sum: f64 = exps.iter().map(|&v| f64::from(v)).sum();
            let inv = (1.0 / sum) as f32;
            let mut out = vec![0.0f32; e];
            for (state, exp) in states.iter().zip(&exps) {
                let p = exp * inv;
                for (value, s) in out.iter_mut().zip(*state) {
                    *value += p * s;
                }
            }
            out
        })
        .collect()
}

/// Mixes a message from the previous pass into a looped layer's input:
/// `(1 - forget) * cur + gain * message`, both gates read from the pair.
fn control(cur: &[f32], message: &[f32], looped: &Loop, which: usize) -> Vec<f32> {
    let mut pair = rms_norm(cur, MIX_EPS);
    pair.extend(rms_norm(message, MIX_EPS));
    let gate = looped.down[which].apply(&pair);
    let gain = looped.gain[which].apply(&gate);
    let forget = looped.forget[which].apply(&gate);
    (0..cur.len())
        .map(|i| (cur[i] - forget[i].tanh() * cur[i]) + gain[i].tanh() * message[i])
        .collect()
}

impl Model {
    /// `W x` for several matrices at once. Those on the device go there
    /// together, as one batch.
    fn products<const N: usize>(&self, jobs: [(&Dense, &[f32]); N]) -> [Vec<f32>; N] {
        let mut out: [Vec<f32>; N] = std::array::from_fn(|_| Vec::new());
        let on_device: Vec<usize> = (0..N).filter(|&i| jobs[i].0.dev.is_some()).collect();
        if let (Some(accel), false) = (&self.accel, on_device.is_empty()) {
            let batch: Vec<_> = on_device
                .iter()
                .map(|&i| {
                    let (dense, x) = jobs[i];
                    (
                        dense.dev.as_ref().expect("filtered"),
                        dense.rows,
                        dense.cols,
                        x,
                    )
                })
                .collect();
            let results = accel
                .products(&batch)
                .expect("the device runs the products");
            for (i, result) in on_device.iter().zip(results) {
                out[*i] = result;
            }
        }
        for (i, (dense, x)) in jobs.iter().enumerate() {
            if dense.dev.is_none() {
                out[i] = dense.apply(x);
            }
        }
        out
    }

    /// A causal convolution over the last four inputs of each channel,
    /// with a residual. `taps` adds input-dependent taps, one set per head.
    /// The slot's history for these channels moves on by one position.
    fn convolve(
        &self,
        cur: &[f32],
        weight: &[f32],
        taps: Option<&[f32]>,
        hist: &mut [f32],
        offset: usize,
    ) -> Vec<f32> {
        let n_conv = self.hp.n_conv;
        let past = n_conv - 1;
        let channels = cur.len();
        let per_head = taps.map(|taps| channels / (taps.len() / n_conv));
        let scale = 1.0 / ((if taps.is_some() { 2 } else { 1 } * n_conv + 1) as f32).sqrt();
        let mut out = vec![0.0f32; channels];
        for c in 0..channels {
            let cell = &mut hist[(offset + c) * past..(offset + c + 1) * past];
            // The window in time order: three past inputs, then this one.
            let x = [cell[0], cell[1], cell[2], cur[c]];
            let w = &weight[c * n_conv..(c + 1) * n_conv];
            let mut sum = 0.0f32;
            for i in 0..n_conv {
                sum += x[i] * w[i];
            }
            if let (Some(taps), Some(per_head)) = (taps, per_head) {
                // The static weights are in time order; these are by lag.
                let head = &taps[c / per_head * n_conv..(c / per_head + 1) * n_conv];
                for lag in 0..n_conv {
                    sum += x[n_conv - 1 - lag] * head[lag];
                }
            }
            out[c] = (cur[c] + sum) * scale;
            cell[0] = x[1];
            cell[1] = x[2];
            cell[2] = x[3];
        }
        out
    }

    /// The mixture of experts: the `used` best ranked, weighted by their
    /// probabilities over the sum of theirs.
    fn experts(
        &self,
        layer: &Layer,
        x: &[f32],
        used: usize,
        slot: i32,
        trace: &mut Option<Trace>,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let logits = layer.router.apply(x);
        let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
        // Ranked with the bias, weighted without it.
        let ranked: Vec<f32> = match &layer.probs_b {
            Some(bias) => probs.iter().zip(bias).map(|(p, b)| p + b).collect(),
            None => probs.clone(),
        };
        let mut order: Vec<usize> = (0..hp.n_expert).collect();
        order.sort_by(|&a, &b| ranked[b].total_cmp(&ranked[a]).then(a.cmp(&b)));
        let chosen = &order[..used];
        let sum: f32 = chosen.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
        let weights: Vec<f32> = chosen
            .iter()
            .map(|&e| probs[e] / sum * hp.expert_scale)
            .collect();
        if let Some(trace) = trace {
            trace("ffn_moe_logits", slot, &logits);
            trace("ffn_moe_probs", slot, &probs);
            let ids: Vec<f32> = chosen.iter().map(|&e| e as f32).collect();
            trace("ffn_moe_topk", slot, &ids);
            trace("ffn_moe_ranked", slot, &ranked);
            trace("ffn_moe_weights_scaled", slot, &weights);
        }

        let n_ff = hp.n_ff_exp;
        let (beta, linear) = (hp.situ_beta, hp.situ_linear_beta);
        let (inv_beta, inv_linear) = (1.0 / beta, 1.0 / linear);
        if let (Some(accel), Some(gate_up), Some(down)) =
            (&self.accel, &layer.gate_up.dev, &layer.down.dev)
        {
            let out = accel
                .experts(
                    (
                        gate_up,
                        layer.gate_up.format,
                        layer.gate_up.scale.as_deref(),
                    ),
                    (down, layer.down.format, layer.down.scale.as_deref()),
                    chosen,
                    &weights,
                    x,
                    n_ff,
                    (beta, linear),
                )
                .expect("the device runs the experts");
            if let Some(trace) = trace {
                trace("ffn_moe_out", slot, &out);
            }
            return out;
        }
        let mut out = vec![0.0f32; hp.n_embd];
        for (&expert, &weight) in chosen.iter().zip(&weights) {
            let gate_up = layer.gate_up.apply(&self.map, expert, x);
            let (gate, up) = gate_up.split_at(n_ff);
            let hidden: Vec<f32> = gate
                .iter()
                .zip(up)
                .map(|(&g, &u)| {
                    let act = (g * inv_beta).tanh() * beta * sigmoid(g);
                    act * ((u * inv_linear).tanh() * linear)
                })
                .collect();
            let down = layer.down.apply(&self.map, expert, &hidden);
            for (value, d) in out.iter_mut().zip(&down) {
                *value += d * weight;
            }
        }
        if let Some(trace) = trace {
            trace("ffn_moe_out", slot, &out);
        }
        out
    }

    /// One layer visit. `slot` is the cache slot, `ip` the physical layer,
    /// `used` the experts the position chooses. `blocks` holds the
    /// normalized residual streams that ended so far.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        state: &mut State,
        slot: usize,
        ip: usize,
        used: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        trace: &mut Option<Trace>,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[ip];
        let pos = state.pos;
        let pinned = state.pinned;
        let cache = &mut state.slots[slot];
        let (e, d, kv) = (hp.n_embd, hp.head_dim, hp.kv_width());
        let label = slot as i32;
        let looped = layer.looped.as_ref();

        // Attention inputs: one on a windowed layer, one each for Q, K and
        // V on a full one, mixed over depth; then the loop's messages.
        let mut inputs: Vec<Vec<f32>> = match &layer.attn_res_query {
            Some(queries) => {
                let mixed = mix(blocks, &cur, queries);
                (0..3)
                    .map(|j| mixed[if layer.full { j } else { 0 }].clone())
                    .collect()
            }
            None => vec![cur.clone(), cur.clone(), cur.clone()],
        };
        if let (Some(messages), Some(looped)) = (messages, looped) {
            for (j, input) in inputs.iter_mut().enumerate() {
                *input = control(input, &messages[j], looped, j);
            }
        }
        for (j, input) in inputs.iter_mut().enumerate() {
            let weight = match (&layer.attn_norm, &layer.qkv_norm) {
                (Some(weight), _) => weight,
                (None, Some(weights)) => &weights[j],
                (None, None) => unreachable!("a layer has one kind of input norm"),
            };
            *input = norm(input, weight, hp.rms_eps);
        }
        let [q_in, k_in, v_in] = [
            inputs[0].as_slice(),
            inputs[1].as_slice(),
            inputs[2].as_slice(),
        ];

        // Projections. Keys and values pass through the convolution; a
        // full layer adds taps computed from the same input.
        let taps = layer
            .conv_proj
            .as_ref()
            .map(|[k, v]| (k.apply(k_in), v.apply(v_in)));
        let [mut q, k_pre, v_pre, mut r, gate] = self.products([
            (&layer.wq, q_in),
            (&layer.wk, k_in),
            (&layer.wv, v_in),
            (&layer.rel, q_in),
            (&layer.gate, q_in),
        ]);
        let mut k = self.convolve(
            &k_pre,
            &layer.k_conv,
            taps.as_ref().map(|taps| taps.0.as_slice()),
            &mut cache.hist,
            0,
        );
        let mut v = self.convolve(
            &v_pre,
            &layer.v_conv,
            taps.as_ref().map(|taps| taps.1.as_slice()),
            &mut cache.hist,
            kv,
        );
        for (value, scale) in q.iter_mut().zip(&layer.q_clip) {
            *value *= scale;
        }
        for head in q.chunks_exact_mut(d) {
            clip(head, hp.qk_clip);
        }
        for head in k.chunks_exact_mut(d) {
            clip(head, hp.qk_clip);
        }
        for head in v.chunks_exact_mut(d) {
            let normed = rms_norm(head, hp.rms_eps);
            head.copy_from_slice(&normed);
        }
        for (value, scale) in r.iter_mut().zip(&layer.rel_clip) {
            *value *= scale;
        }
        for head in r.chunks_exact_mut(hp.n_rel) {
            clip(head, hp.rel_clip);
        }
        if layer.full {
            // Queries sharpen with the logarithm of the position, past a
            // floor.
            let x = ((pos as f32 + 1.0) * (1.0 / hp.log_scale_floor)).max(1.0);
            let tau = x.ln() * hp.log_scale_alpha + 1.0;
            for value in q.iter_mut().chain(r.iter_mut()) {
                *value *= tau;
            }
        }
        let sinks = layer.sink.apply(q_in);
        if let Some(trace) = trace {
            trace("Qcur", label, &q);
            trace("Kcur", label, &k);
            trace("Vcur", label, &v);
            trace("Rcur", label, &r);
        }

        // This position joins the cache before it is attended to.
        if !layer.full && pos - cache.first >= 2 * hp.window {
            // Nothing further back than the window is ever read again.
            let drop = pos - cache.first - (hp.window - 1);
            if cache.first == 0 && cache.head_k.is_empty() && pinned > 0 {
                // The pinned head is kept, apart from the window.
                let head = pinned.min(drop) * kv;
                cache.head_k.extend_from_slice(&cache.k[..head]);
                cache.head_v.extend_from_slice(&cache.v[..head]);
            }
            cache.k.drain(..drop * kv);
            cache.v.drain(..drop * kv);
            cache.first += drop;
        }
        cache.k.extend_from_slice(&k);
        cache.v.extend_from_slice(&v);
        let oldest = if layer.full {
            0
        } else {
            (pos + 1).saturating_sub(hp.window)
        };

        let kq_scale = 1.0 / (d as f32).sqrt();
        let group = hp.n_head / hp.n_head_kv;
        let seen = &*cache;
        let heads: Vec<Vec<f32>> = {
            let attend = |h: usize| -> Vec<f32> {
                let g = h / group;
                let query = &q[h * d..(h + 1) * d];
                let rel = &r[h * hp.n_rel..(h + 1) * hp.n_rel];
                // The sink is one more entry in the softmax, with a zero
                // value: its logit is taken off every score, and exp(0)
                // joins the denominator.
                let scores: Vec<f32> = (oldest..=pos)
                    .map(|p0| {
                        let keys = &seen.at(p0, kv).0[g * d..(g + 1) * d];
                        let distance = pos - p0;
                        let bias = if distance < hp.extent {
                            dot(
                                &layer.rel_bias[distance * hp.n_rel..(distance + 1) * hp.n_rel],
                                rel,
                            )
                        } else {
                            0.0
                        };
                        kq_scale * dot(query, keys) + (bias - sinks[h])
                    })
                    .collect();
                let max = scores.iter().copied().fold(0.0f32, f32::max);
                let mut total = f64::from((-max).exp());
                let mut out = vec![0.0f32; d];
                for (p0, score) in (oldest..=pos).zip(&scores) {
                    let w = (score - max).exp();
                    total += f64::from(w);
                    let values = &seen.at(p0, kv).1[g * d..(g + 1) * d];
                    for (value, x) in out.iter_mut().zip(values) {
                        *value += w * x;
                    }
                }
                let inv = (1.0 / total) as f32;
                for value in &mut out {
                    *value *= inv;
                }
                out
            };
            let threads = std::thread::available_parallelism().map_or(4, usize::from);
            if pos - oldest < 64 || threads < 2 {
                (0..hp.n_head).map(attend).collect()
            } else {
                let attend = &attend;
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..hp.n_head)
                        .map(|h| scope.spawn(move || attend(h)))
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| handle.join().expect("an attention head panicked"))
                        .collect()
                })
            }
        };
        let mut attended: Vec<f32> = heads.concat();
        if let Some(trace) = trace {
            trace("kqv_out", label, &attended);
        }
        for (value, g) in attended.iter_mut().zip(&gate) {
            *value *= sigmoid(*g);
        }
        let attn = self.convolve(
            &self.products([(&layer.wo, attended.as_slice())])[0],
            &layer.attn_post_conv,
            None,
            &mut cache.hist,
            2 * kv,
        );

        // The first layer of a block starts a new residual stream, and the
        // one that ends here joins the blocks.
        let ffn_inp: Vec<f32> = if ip.is_multiple_of(hp.block) {
            blocks.push(rms_norm(&cur, MIX_EPS));
            attn
        } else {
            if let Some(trace) = trace {
                trace("attn_out", label, &attn);
            }
            cur.iter().zip(&attn).map(|(a, b)| a + b).collect()
        };
        if let Some(trace) = trace {
            trace("ffn_inp", label, &ffn_inp);
        }

        let mut x = mix(blocks, &ffn_inp, &layer.ffn_res_query).remove(0);
        if let (Some(messages), Some(looped)) = (messages, looped) {
            x = control(&x, &messages[3], looped, 3);
        }
        let x = norm(&x, &layer.ffn_norm, hp.rms_eps);
        let moe = self.experts(layer, &x, used, label, trace);
        let cache = &mut state.slots[slot];
        let ffn = self.convolve(
            &moe,
            &layer.ffn_post_conv,
            None,
            &mut cache.hist,
            2 * kv + e,
        );
        let out: Vec<f32> = ffn_inp.iter().zip(&ffn).map(|(a, b)| a + b).collect();
        if let Some(trace) = trace {
            trace("ffn_out", label, &ffn);
            trace("l_out", label, &out);
        }
        out
    }

    /// Evaluates several positions in a row and returns the last one's
    /// final hidden state. On the device they go through the graph
    /// together, which is much faster than one at a time and gives each
    /// the same numbers.
    pub fn steps(&self, state: &mut State, inputs: &[Input]) -> Vec<f32> {
        assert!(!inputs.is_empty(), "no positions to evaluate");
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let (Some(graph), Some(accel), Some(dev)) = (&self.graph, &self.accel, &mut state.dev) {
            let mut hidden = Vec::new();
            // A batch chooses one number of experts, so where an image's
            // positions choose fewer, images and text go apart.
            let runs: Vec<&[Input]> = match self.image_experts {
                Some(_) => inputs.chunk_by(|a, b| is_image(a) == is_image(b)).collect(),
                None => vec![inputs],
            };
            for run in runs {
                let used = self.experts_for(is_image(&run[0]));
                // As few batches as hold them, of even sizes: a short last
                // batch would share its experts' weights among fewer.
                let batches = run.len().div_ceil(super::graph::MAX_BATCH);
                for inputs in run.chunks(run.len().div_ceil(batches)) {
                    let mut rows = Vec::with_capacity(inputs.len() * self.hp.n_embd);
                    for input in inputs {
                        rows.extend(self.enter(input, &mut None));
                    }
                    hidden = self
                        .step_on_device(
                            graph,
                            accel,
                            dev,
                            state.pos,
                            &rows,
                            used,
                            Head::Skip,
                            false,
                            &mut None,
                        )
                        .expect("the device runs the positions")
                        .0;
                    state.pos += inputs.len();
                }
            }
            dev.release(accel).expect("the device has memory");
            return hidden;
        }
        let mut hidden = Vec::new();
        for &input in inputs {
            hidden = self.step(state, input, None);
        }
        hidden
    }

    /// Evaluates several positions in a row, each with exactly the numbers
    /// it gets one at a time, and returns the last one's final hidden
    /// state and the scores `head` asks for: for each position the same
    /// bits as [`Model::step_scored`] after [`Model::step`]s, with the
    /// positions on the device going through the graph together.
    pub fn steps_scored(
        &self,
        state: &mut State,
        inputs: &[Input],
        head: Head,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        assert!(!inputs.is_empty(), "no positions to evaluate");
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let (Some(graph), Some(accel), Some(dev)) = (&self.graph, &self.accel, &mut state.dev) {
            // What generation appends: text, which chooses every expert
            // a position may.
            assert!(
                self.image_experts.is_none() || !inputs.iter().any(is_image),
                "an image's positions go through `steps`"
            );
            let used = self.experts_for(false);
            let mut out = (Vec::new(), None);
            let chunks = inputs.chunks(super::graph::MAX_BATCH);
            let last = chunks.len() - 1;
            for (i, inputs) in chunks.enumerate() {
                let mut rows = Vec::with_capacity(inputs.len() * self.hp.n_embd);
                for input in inputs {
                    rows.extend(self.enter(input, &mut None));
                }
                let wanted = if i == last { head } else { Head::Skip };
                out = self
                    .step_on_device(
                        graph, accel, dev, state.pos, &rows, used, wanted, true, &mut None,
                    )
                    .expect("the device runs the positions");
                state.pos += inputs.len();
            }
            dev.release(accel).expect("the device has memory");
            let (hidden, scores) = out;
            let scores = match (head, scores) {
                (Head::Skip, _) => None,
                (_, Some(scores)) => Some(scores),
                (head, None) => Some(self.head_rows(&hidden, head)),
            };
            return (hidden, scores);
        }
        let (rest, last) = inputs.split_at(inputs.len() - 1);
        for &input in rest {
            self.step(state, input, None);
        }
        let hidden = self.step(state, last[0], None);
        let scores = match head {
            Head::Skip => None,
            head => Some(self.head_rows(&hidden, head)),
        };
        (hidden, scores)
    }

    /// [`Model::logits`], cut down to the rows `head` asks for.
    fn head_rows(&self, hidden: &[f32], head: Head) -> Vec<f32> {
        let logits = self.logits(hidden);
        match head {
            Head::Rows(ids) => ids.iter().map(|&id| logits[id as usize]).collect(),
            _ => logits,
        }
    }

    /// What a position starts from: a token's embedding, normalized, or
    /// an image's as it is.
    fn enter(&self, input: &Input, trace: &mut Option<Trace>) -> Vec<f32> {
        let hp = &self.hp;
        match *input {
            Input::Token(id) => {
                assert!(
                    (id as usize) < hp.vocab,
                    "token {id} is outside the vocabulary"
                );
                let embd = self.tok_embd.row(&self.map, id as usize);
                if let Some(trace) = trace {
                    trace("embd", -1, &embd);
                }
                norm(&embd, &self.tok_norm, hp.rms_eps)
            }
            Input::Embedding(embd) => {
                assert_eq!(embd.len(), hp.n_embd, "an embedding is n_embd values");
                embd.to_vec()
            }
        }
    }

    /// Evaluates one position and returns the final hidden state, from
    /// which [`Model::logits`] gives the next-token scores.
    pub fn step(&self, state: &mut State, input: Input, trace: Option<Trace>) -> Vec<f32> {
        self.advance(state, input, false, trace).0
    }

    /// Evaluates one position and returns its final hidden state and the
    /// next-token scores [`Model::logits`] would give for it. On the
    /// device the scores come out of the same run as the position.
    pub fn step_scored(&self, state: &mut State, input: Input) -> (Vec<f32>, Vec<f32>) {
        let (hidden, scores) = self.advance(state, input, true, None);
        let scores = scores.unwrap_or_else(|| self.logits(&hidden));
        (hidden, scores)
    }

    /// One position; with `scored`, its next-token scores too where the
    /// device computes them.
    fn advance(
        &self,
        state: &mut State,
        input: Input,
        scored: bool,
        mut trace: Option<Trace>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let _ = scored;
        let hp = &self.hp;
        let trace = &mut trace;
        let used = self.experts_for(is_image(&input));
        let mut cur = self.enter(&input, trace);
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let (Some(graph), Some(accel), Some(dev)) = (&self.graph, &self.accel, &mut state.dev) {
            let head = if scored { Head::All } else { Head::Skip };
            let out = self
                .step_on_device(graph, accel, dev, state.pos, &cur, used, head, false, trace)
                .expect("the device runs the position");
            state.pos += 1;
            return out;
        }
        let (start, end) = (hp.loop_start, hp.loop_end);
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        for il in 0..start {
            cur = self.layer(state, il, il, used, cur, &mut blocks, None, trace);
        }
        // Every pass over the core starts again from here. From the second
        // on, each layer also hears from the pass before: its blocks after
        // the first, and its output.
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..hp.loop_count {
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Vec<f32> = Vec::new();
            if pass > 0 {
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank_out = std::mem::replace(&mut cur, prelude.clone());
                blocks = prelude_blocks.clone();
            }
            for ip in start..end {
                if pass == 0 {
                    cur = self.layer(state, ip, ip, used, cur, &mut blocks, None, trace);
                    continue;
                }
                let slot = hp.n_layer + (pass - 1) * (end - start) + (ip - start);
                let looped = self.layers[ip].looped.as_ref().expect("a core layer loops");
                let messages = mix(&bank, &bank_out, &looped.msg_query);
                cur = self.layer(
                    state,
                    slot,
                    ip,
                    used,
                    cur,
                    &mut blocks,
                    Some(&messages),
                    trace,
                );
            }
        }
        for il in end..hp.n_layer {
            cur = self.layer(state, il, il, used, cur, &mut blocks, None, trace);
        }
        let mixed = mix(&blocks, &cur, &self.output_res_query).remove(0);
        let hidden = norm(&mixed, &self.output_norm, hp.rms_eps);
        if let Some(trace) = trace {
            trace("result_norm", -1, &hidden);
        }
        state.pos += 1;
        (hidden, None)
    }

    /// Next-token scores from a final hidden state, one per vocabulary
    /// entry.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let [mut logits] = self.products([(&self.output, hidden)]);
        let cap = self.hp.softcap;
        if cap != 0.0 {
            let inv = 1.0 / cap;
            for value in &mut logits {
                *value = (*value * inv).tanh() * cap;
            }
        }
        logits
    }
}
