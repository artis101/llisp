// The steps of a position that are not a product with a weight matrix.
// Together with the matvec kernels they are the whole graph, so that a
// position is one command buffer and never returns to the processor.
//
// Every kernel works in two buffers of floats:
//
//   buffer 0  m, the position's working memory. Every intermediate vector
//             lives here at an offset the host chose.
//   buffer 1  c, the model's small constants: norm gains, clips, queries,
//             convolution weights, the relative-position tables.
//
// Offsets in a kernel's parameters are counted in floats. NONE marks an
// input that is not there. Buffers 2 and 3 are a kernel's own extras and
// buffer 4 its parameters.

#define NONE 0xffffffffu

// ---------------------------------------------------------------------
// Normalize rows. One threadgroup per row of `n` values.
//
// mode 0: x / sqrt(mean(x^2) + eps)
// mode 1: x * eps / max(|x|, eps), the L2 norm brought down to at most eps
//
// `pre` multiplies each value before the norm (one constant per value of
// every row); `post` multiplies after it (one constant per value, the
// same for every row).

struct NormParams {
    uint src;
    uint dst;
    uint rows;
    uint n;
    uint mode;
    float eps;
    uint pre;
    uint post;
};

kernel void norm_rows(device float *m [[buffer(0)]],
                      device const float *c [[buffer(1)]],
                      constant NormParams &p [[buffer(4)]],
                      uint3 group [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint at = group.x * p.n;
    float sum = 0.0f;
    for (uint i = lane; i < p.n; i += LANES) {
        float v = m[p.src + at + i];
        if (p.pre != NONE) {
            v *= c[p.pre + at + i];
        }
        sum += v * v;
    }
    const float total = simd_sum(sum);
    const float scale = p.mode == 0
        ? 1.0f / sqrt(total / float(p.n) + p.eps)
        : (1.0f / max(sqrt(total), p.eps)) * p.eps;
    for (uint i = lane; i < p.n; i += LANES) {
        float v = m[p.src + at + i];
        if (p.pre != NONE) {
            v *= c[p.pre + at + i];
        }
        v *= scale;
        if (p.post != NONE) {
            v *= c[p.post + i];
        }
        m[p.dst + at + i] = v;
    }
}

// The same for one long row, spread over a whole threadgroup: a SIMD
// group can only add up its own 32 lanes, so each writes its part to
// memory the threadgroup shares and every thread adds the parts.

#define WIDE_GROUPS 16

kernel void norm_wide(device float *m [[buffer(0)]],
                      device const float *c [[buffer(1)]],
                      constant NormParams &p [[buffer(4)]],
                      uint tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[WIDE_GROUPS];
    const uint threads = uint(groups) * LANES;
    float sum = 0.0f;
    for (uint i = tid; i < p.n; i += threads) {
        float v = m[p.src + i];
        if (p.pre != NONE) {
            v *= c[p.pre + i];
        }
        sum += v * v;
    }
    const float mine = simd_sum(sum);
    if (lane == 0) {
        part[sg] = mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < groups; g++) {
        total += part[g];
    }
    const float scale = p.mode == 0
        ? 1.0f / sqrt(total / float(p.n) + p.eps)
        : (1.0f / max(sqrt(total), p.eps)) * p.eps;
    for (uint i = tid; i < p.n; i += threads) {
        float v = m[p.src + i];
        if (p.pre != NONE) {
            v *= c[p.pre + i];
        }
        v *= scale;
        if (p.post != NONE) {
            v *= c[p.post + i];
        }
        m[p.dst + i] = v;
    }
}

// ---------------------------------------------------------------------
// Attention over depth. One threadgroup per query. Each of up to 8
// states is `e` floats in m, already normalized; the output for query q
// is the states averaged with weights softmax(state . query / sqrt(e)).

struct MixParams {
    uint e;
    uint states;
    uint queries;   // how many, one threadgroup each
    uint query;     // in c: `queries` runs of e
    uint dst;       // in m: `queries` runs of e
    uint state[8];  // in m
};

kernel void depth_mix(device float *m [[buffer(0)]],
                      device const float *c [[buffer(1)]],
                      constant MixParams &p [[buffer(4)]],
                      uint3 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[8 * WIDE_GROUPS];
    const uint threads = uint(groups) * LANES;
    const uint q = group.x;
    device const float *query = c + p.query + q * p.e;
    for (uint s = 0; s < p.states; s++) {
        float sum = 0.0f;
        for (uint i = tid; i < p.e; i += threads) {
            sum += m[p.state[s] + i] * query[i];
        }
        const float mine = simd_sum(sum);
        if (lane == 0) {
            part[s * WIDE_GROUPS + sg] = mine;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / sqrt(float(p.e));
    float score[8];
    float top = -INFINITY;
    for (uint s = 0; s < p.states; s++) {
        float sum = 0.0f;
        for (uint g = 0; g < groups; g++) {
            sum += part[s * WIDE_GROUPS + g];
        }
        score[s] = sum * scale;
        top = max(top, score[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < p.states; s++) {
        score[s] = exp(score[s] - top);
        total += score[s];
    }
    const float inv = 1.0f / total;
    for (uint i = tid; i < p.e; i += threads) {
        float out = 0.0f;
        for (uint s = 0; s < p.states; s++) {
            out += score[s] * inv * m[p.state[s] + i];
        }
        m[p.dst + q * p.e + i] = out;
    }
}

// ---------------------------------------------------------------------
// The loop's gate. One thread per value.
//
// out = (cur - tanh(FORGET g) * cur) + tanh(GAIN g) * message
//
// where g, `rank` floats in m, is already DOWN [norm(cur); norm(message)].

struct ControlParams {
    uint e;
    uint rank;
    uint cur;
    uint message;
    uint g;
    uint gain;      // in c: e rows of rank
    uint forget;    // in c: e rows of rank
    uint dst;
};

kernel void control(device float *m [[buffer(0)]],
                    device const float *c [[buffer(1)]],
                    constant ControlParams &p [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.e) {
        return;
    }
    float gain = 0.0f;
    float forget = 0.0f;
    for (uint r = 0; r < p.rank; r++) {
        const float g = m[p.g + r];
        gain += c[p.gain + i * p.rank + r] * g;
        forget += c[p.forget + i * p.rank + r] * g;
    }
    const float cur = m[p.cur + i];
    m[p.dst + i] = (cur - tanh(forget) * cur) + tanh(gain) * m[p.message + i];
}

// ---------------------------------------------------------------------
// The causal convolution over the last four inputs of each channel, with
// its residual. One thread per channel. The channel's history (buffer 2,
// three floats per channel, oldest first) moves on by one position.
//
// `taps`, if there, are input-dependent taps in m, four per head, indexed
// by lag; the weights in c are four per channel, in time order. `add`, if
// there, is one more vector in m added to the result.

struct ConvParams {
    uint channels;
    uint src;
    uint dst;
    uint weight;    // in c
    uint taps;      // in m, or NONE
    uint per_head;  // channels that share one set of taps
    uint history;   // in buffer 2, counted in channels
    uint add;       // in m, or NONE
    float scale;
};

kernel void conv(device float *m [[buffer(0)]],
                 device const float *c [[buffer(1)]],
                 device float *history [[buffer(2)]],
                 constant ConvParams &p [[buffer(4)]],
                 uint ch [[thread_position_in_grid]]) {
    if (ch >= p.channels) {
        return;
    }
    device float *cell = history + (p.history + ch) * 3;
    const float cur = m[p.src + ch];
    const float4 x = float4(cell[0], cell[1], cell[2], cur);
    float sum = dot(x, float4(*(device const packed_float4 *)(c + p.weight + ch * 4)));
    if (p.taps != NONE) {
        const float4 t = float4(*(device const packed_float4 *)(m + p.taps + (ch / p.per_head) * 4));
        sum += dot(x.wzyx, t);
    }
    float out = (cur + sum) * p.scale;
    if (p.add != NONE) {
        out += m[p.add + ch];
    }
    cell[0] = x.y;
    cell[1] = x.z;
    cell[2] = x.w;
    m[p.dst + ch] = out;
}

// ---------------------------------------------------------------------
// This position's keys and values join the cache, as halves. One thread
// per value. Buffers 2 and 3 are the slot's key and value caches, `kv`
// halves per position.

struct StoreParams {
    uint kv;
    uint k;
    uint v;
    uint pos;
};

kernel void store_kv(device const float *m [[buffer(0)]],
                     device half *keys [[buffer(2)]],
                     device half *values [[buffer(3)]],
                     constant StoreParams &p [[buffer(4)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.kv) {
        return;
    }
    keys[ulong(p.pos) * p.kv + i] = half(m[p.k + i]);
    values[ulong(p.pos) * p.kv + i] = half(m[p.v + i]);
}

// ---------------------------------------------------------------------
// Attention, in three runs that share a scratch buffer of one float per
// (head, cached position in view): the scores, then the softmax weights
// in their place, then the values those weights average.
//
// score(p0) = kq_scale * q . K[p0] + bias[pos - p0] . r - sink
//
// where the bias term is there only for distances below `extent`. The
// sink is one more entry of the softmax with a score of zero and no
// value. The result is multiplied by sigmoid(gate).

struct AttendParams {
    uint d;         // values per head
    uint n_rel;
    uint extent;
    uint kv;        // halves per cached position
    uint share;     // query heads per cached head
    uint heads;
    uint pos;
    uint oldest;    // the first cached position in view
    uint q;         // in m: heads runs of d
    uint r;         // in m: heads runs of n_rel
    uint sinks;     // in m: one per head
    uint gate;      // in m: heads runs of d
    uint bias;      // in c: extent runs of n_rel
    uint dst;       // in m: heads runs of d
    float kq_scale;
};

// One thread per (position in view, head).
kernel void attend_scores(device const float *m [[buffer(0)]],
                          device const float *c [[buffer(1)]],
                          device const half *keys [[buffer(2)]],
                          device float *scratch [[buffer(3)]],
                          constant AttendParams &p [[buffer(4)]],
                          uint2 at [[thread_position_in_grid]]) {
    const uint count = p.pos - p.oldest + 1;
    const uint h = at.y;
    if (at.x >= count || h >= p.heads) {
        return;
    }
    const uint p0 = p.oldest + at.x;
    device const float *q = m + p.q + h * p.d;
    device const half *key = keys + ulong(p0) * p.kv + (h / p.share) * p.d;
    float score = 0.0f;
    for (uint i = 0; i < p.d; i += 4) {
        score += dot(float4(*(device const packed_float4 *)(q + i)),
                     float4(*(device const packed_half4 *)(key + i)));
    }
    score *= p.kq_scale;
    const uint distance = p.pos - p0;
    if (distance < p.extent) {
        device const float *b = c + p.bias + distance * p.n_rel;
        device const float *r = m + p.r + h * p.n_rel;
        for (uint i = 0; i < p.n_rel; i++) {
            score += b[i] * r[i];
        }
    }
    scratch[h * count + at.x] = score - m[p.sinks + h];
}

// One wide threadgroup per head: its scores become softmax weights.
kernel void attend_weights(device float *scratch [[buffer(2)]],
                           constant AttendParams &p [[buffer(4)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[WIDE_GROUPS];
    const uint threads = uint(groups) * LANES;
    const uint count = p.pos - p.oldest + 1;
    device float *row = scratch + group.x * count;
    float top = -INFINITY;
    for (uint i = tid; i < count; i += threads) {
        top = max(top, row[i]);
    }
    const float mine = simd_max(top);
    if (lane == 0) {
        part[sg] = mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The sink's score of zero is part of the maximum.
    top = 0.0f;
    for (uint g = 0; g < groups; g++) {
        top = max(top, part[g]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint i = tid; i < count; i += threads) {
        sum += exp(row[i] - top);
    }
    const float added = simd_sum(sum);
    if (lane == 0) {
        part[sg] = added;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = exp(-top);
    for (uint g = 0; g < groups; g++) {
        total += part[g];
    }
    const float inv = 1.0f / total;
    for (uint i = tid; i < count; i += threads) {
        row[i] = exp(row[i] - top) * inv;
    }
}

// One thread per (value index, head).
kernel void attend_values(device float *m [[buffer(0)]],
                          device const half *values [[buffer(2)]],
                          device const float *scratch [[buffer(3)]],
                          constant AttendParams &p [[buffer(4)]],
                          uint2 at [[thread_position_in_grid]]) {
    const uint h = at.y;
    if (at.x >= p.d || h >= p.heads) {
        return;
    }
    const uint count = p.pos - p.oldest + 1;
    device const float *weight = scratch + h * count;
    device const half *value = values + ulong(p.oldest) * p.kv + (h / p.share) * p.d + at.x;
    float sum = 0.0f;
    for (uint i = 0; i < count; i++) {
        sum += weight[i] * float(value[ulong(i) * p.kv]);
    }
    const float gate = m[p.gate + h * p.d + at.x];
    m[p.dst + h * p.d + at.x] = sum * (1.0f / (1.0f + exp(-gate)));
}

// ---------------------------------------------------------------------
// Routing. One threadgroup, a thread per expert: each finds its own place
// in the order. From the router's `n` logits in m: the `k` experts
// with the highest sigmoid + bias (ties to the lower index), written as
// uints, and their weights: the sigmoids, normalized to sum to `scale`.

struct TopkParams {
    uint n;
    uint k;
    uint logits;    // in m
    uint bias;      // in c, or NONE
    uint ids;       // in m, as uints
    uint weights;   // in m
    float scale;
};

kernel void topk(device float *m [[buffer(0)]],
                 device const float *c [[buffer(1)]],
                 constant TopkParams &p [[buffer(4)]],
                 uint e [[thread_index_in_threadgroup]]) {
    threadgroup float chosen[8];
    const bool real = e < p.n;
    const float prob = real ? 1.0f / (1.0f + exp(-m[p.logits + e])) : 0.0f;
    const float rank = p.bias != NONE && real ? prob + c[p.bias + e] : prob;
    // How many experts come before this one.
    uint place = 0;
    for (uint j = 0; j < p.n; j++) {
        const float other_prob = 1.0f / (1.0f + exp(-m[p.logits + j]));
        const float other = p.bias != NONE ? other_prob + c[p.bias + j] : other_prob;
        place += uint(other > rank || (other == rank && j < e));
    }
    const bool taken = real && place < p.k;
    if (taken) {
        chosen[place] = prob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (taken) {
        float sum = 0.0f;
        for (uint j = 0; j < p.k; j++) {
            sum += chosen[j];
        }
        sum += 1e-20f;
        ((device uint *)(m + p.ids))[place] = e;
        m[p.weights + place] = prob / sum * p.scale;
    }
}

// ---------------------------------------------------------------------
// The expert activation. One thread per hidden value of each expert.
//
// out = beta * tanh(gate / beta) * sigmoid(gate) * linear * tanh(up / linear)

struct SituParams {
    uint experts;
    uint n_ff;
    uint src;       // in m: experts runs of gate (n_ff) then up (n_ff)
    uint dst;       // in m: experts runs of n_ff
    float beta;
    float linear;
};

kernel void situ_at(device float *m [[buffer(0)]],
                 constant SituParams &p [[buffer(4)]],
                 uint at [[thread_position_in_grid]]) {
    if (at >= p.experts * p.n_ff) {
        return;
    }
    const uint expert = at / p.n_ff;
    const uint i = at % p.n_ff;
    const float gate = m[p.src + expert * 2 * p.n_ff + i];
    const float up = m[p.src + expert * 2 * p.n_ff + p.n_ff + i];
    const float act = tanh(gate * (1.0f / p.beta)) * p.beta * (1.0f / (1.0f + exp(-gate)));
    m[p.dst + at] = act * (tanh(up * (1.0f / p.linear)) * p.linear);
}

// ---------------------------------------------------------------------
// The experts' outputs, weighted and added in order. One thread per value.

struct SumParams {
    uint experts;
    uint width;
    uint src;       // in m: experts runs of width
    uint weights;   // in m: one per expert
    uint dst;       // in m
};

kernel void weighted_sum_at(device float *m [[buffer(0)]],
                         constant SumParams &p [[buffer(4)]],
                         uint at [[thread_position_in_grid]]) {
    if (at >= p.width) {
        return;
    }
    float sum = 0.0f;
    for (uint e = 0; e < p.experts; e++) {
        sum += m[p.src + e * p.width + at] * m[p.weights + e];
    }
    m[p.dst + at] = sum;
}
