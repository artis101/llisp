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
//
// The loop's gates read their matrices from the constants, or, where the
// host found nothing in the low half of any of their floats, from n: the
// top halves alone (see bf16.metal), which is half the memory to fetch and
// the same numbers. A kernel's `narrow` says which, and its offsets are
// then counted in halves.

// The float whose top half is `bits`.
static inline float widened(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline float4 widened4(device const ushort *v) {
    return as_type<float4>(uint4(ushort4(*(device const packed_ushort4 *)v)) << 16);
}
//
// A batch of positions goes through each step together. Every position
// has its own working memory with the same layout, `step` floats after
// the one before (buffer 5), and the grid's third dimension is the
// position within the batch: a kernel moves `m` to its position's memory
// first, and from there on is written for one position. What positions
// share, and what one takes from those before it, is said at each kernel.

struct Spread {
    uint step;
};

#define POSITION(z) m += ulong(z) * sp.step;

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

// One row, by one SIMD group; `m` is the position's already.
static inline void norm_row(device float *m,
                            device const float *c,
                            constant NormParams &p,
                            uint row,
                            ushort lane) {
    const uint at = row * p.n;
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

kernel void norm_rows(device float *m [[buffer(0)]],
                      device const float *c [[buffer(1)]],
                      constant NormParams &p [[buffer(4)]],
                      constant Spread &sp [[buffer(5)]],
                      uint3 group [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    POSITION(group.z)
    norm_row(m, c, p, group.x, lane);
}

// The per-head norms of a layer's q, k, v and rel, four runs of
// `norm_rows`, as one: a SIMD group for each row of any of them, which does
// for it what `norm_rows` does. The rows of k and v, once normalized, also
// join the cache as `store_kv` puts them there (buffers 2 and 3), so that
// a layer takes one run for all of it and not five.

struct HeadsParams {
    NormParams part[4];     // q, k, v, rel
    uint kv;                // the rows of k, and of v, are kv floats
    uint pos;               // the batch's first position
    uint cap;               // positions the caches have room for
};

kernel void head_norms(device float *m [[buffer(0)]],
                       device const float *c [[buffer(1)]],
                       device half *keys [[buffer(2)]],
                       device half *values [[buffer(3)]],
                       constant HeadsParams &p [[buffer(4)]],
                       constant Spread &sp [[buffer(5)]],
                       uint3 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    POSITION(group.z)
    uint row = group.x;
    uint which = 0;
    while (which < 3 && row >= p.part[which].rows) {
        row -= p.part[which].rows;
        which++;
    }
    constant NormParams &part = p.part[which];
    if (row >= part.rows) {
        return;
    }
    norm_row(m, c, part, row, lane);
    if (which == 1 || which == 2) {
        // What this lane just wrote, as halves: the floats `store_kv`
        // would read.
        const ulong pos = p.pos + group.z;
        const uint at = row * part.n;
        for (uint i = lane; i < part.n; i += LANES) {
            const half h = half(m[part.dst + at + i]);
            if (which == 1) {
                keys[pos * p.kv + at + i] = h;
            } else {
                values[ulong(at + i) * p.cap + pos] = h;
            }
        }
    }
}

// The same for one long row, spread over a whole threadgroup: a SIMD
// group can only add up its own 32 lanes, so each writes its part to
// memory the threadgroup shares and every thread adds the parts.

#define WIDE_GROUPS 16

// The row of `p`, by the whole threadgroup; `m` is the position's already.
static inline void norm_long(device float *m,
                             device const float *c,
                             constant NormParams &p,
                             threadgroup float *part,
                             uint tid,
                             ushort lane,
                             ushort sg,
                             ushort groups) {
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

kernel void norm_wide(device float *m [[buffer(0)]],
                      device const float *c [[buffer(1)]],
                      constant NormParams &p [[buffer(4)]],
                      constant Spread &sp [[buffer(5)]],
                      uint3 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[WIDE_GROUPS];
    POSITION(group.z)
    norm_long(m, c, p, part, tid, lane, sg, groups);
}

// What `norm_wide` does as gpu.rs runs it, with 256 threads, by a
// threadgroup of any multiple of 256, every thread of which calls it: the
// first 256 add up the squares as those 256 do, and all of them write.
#define NORM_THREADS 256

static inline void norm_as_wide(device float *m,
                                device const float *c,
                                constant NormParams &p,
                                threadgroup float *part,
                                uint tid,
                                ushort lane,
                                uint threads) {
    if (tid < NORM_THREADS) {
        float sum = 0.0f;
        for (uint i = tid; i < p.n; i += NORM_THREADS) {
            float v = m[p.src + i];
            if (p.pre != NONE) {
                v *= c[p.pre + i];
            }
            sum += v * v;
        }
        const float mine = simd_sum(sum);
        if (lane == 0) {
            part[tid / LANES] = mine;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < NORM_THREADS / LANES; g++) {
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

// Up to three long rows at once, the three inputs of a layer's attention:
// a threadgroup for each, which does what `norm_wide` does for it.

struct WidesParams {
    NormParams part[3];
};

kernel void norm_wides(device float *m [[buffer(0)]],
                       device const float *c [[buffer(1)]],
                       constant WidesParams &p [[buffer(4)]],
                       constant Spread &sp [[buffer(5)]],
                       uint3 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[WIDE_GROUPS];
    if (group.x >= 3) {
        return;
    }
    POSITION(group.z)
    norm_long(m, c, p.part[group.x], part, tid, lane, sg, groups);
}

// ---------------------------------------------------------------------
// Attention over depth. One threadgroup per query. Each of up to 8
// states is `e` floats in m, normalized already but for the last, which
// is normalized here, as `norm_wide` would (mode 0, with `eps`); the
// output for query q is the states averaged with weights
// softmax(state . query / sqrt(e)).

struct MixParams {
    uint e;
    uint states;
    uint queries;   // how many, one threadgroup each
    uint query;     // in c: `queries` runs of e
    uint dst;       // in m: `queries` runs of e
    uint state[8];  // in m
    float eps;
};

// gpu.rs gives it as many threads as it can, a multiple of 256 up to
// MIX_THREADS. Each 256 of them work as one threadgroup of 256 would, on
// their own share of the states: the first 256 find the norm as
// `norm_wide` does with its eight SIMD groups, and each quarter adds up
// the products of states q, q + 4, ... (q its quarter) in the order 256
// threads add them; the output is spread over all of them.
#define MIX_THREADS 1024
#define MIX_PART 256

// Query `q`, by the whole threadgroup; `m` is the position's already.
static inline void mix_query(device float *m,
                             device const float *c,
                             constant MixParams &p,
                             threadgroup float *part,
                             threadgroup float *norms,
                             uint q,
                             uint tid,
                             ushort lane,
                             ushort groups) {
    const uint threads = uint(groups) * LANES;
    const uint quarters = threads / MIX_PART;
    const uint quarter = tid / MIX_PART;
    const uint t = tid % MIX_PART;
    const uint sg = t / LANES;
    device const float *query = c + p.query + q * p.e;
    // The last state's norm, added up as `norm_wide` adds it.
    const uint last = p.states - 1;
    if (quarter == 0) {
        float square = 0.0f;
        for (uint i = t; i < p.e; i += MIX_PART) {
            const float v = m[p.state[last] + i];
            square += v * v;
        }
        const float squares = simd_sum(square);
        if (lane == 0) {
            norms[sg] = squares;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float whole = 0.0f;
    for (uint g = 0; g < MIX_PART / LANES; g++) {
        whole += norms[g];
    }
    const float norm = 1.0f / sqrt(whole / float(p.e) + p.eps);
    for (uint s = quarter; s < p.states; s += quarters) {
        const float by = s == last ? norm : 1.0f;
        float sum = 0.0f;
        for (uint i = t; i < p.e; i += MIX_PART) {
            sum += (m[p.state[s] + i] * by) * query[i];
        }
        const float mine = simd_sum(sum);
        if (lane == 0) {
            part[s * (MIX_PART / LANES) + sg] = mine;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / sqrt(float(p.e));
    float score[8];
    float top = -INFINITY;
    for (uint s = 0; s < p.states; s++) {
        float sum = 0.0f;
        for (uint g = 0; g < MIX_PART / LANES; g++) {
            sum += part[s * (MIX_PART / LANES) + g];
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
            const float by = s == last ? norm : 1.0f;
            out += score[s] * inv * (m[p.state[s] + i] * by);
        }
        m[p.dst + q * p.e + i] = out;
    }
}

kernel void depth_mix(device float *m [[buffer(0)]],
                      device const float *c [[buffer(1)]],
                      constant MixParams &p [[buffer(4)]],
                      constant Spread &sp [[buffer(5)]],
                      uint3 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]],
                      ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[8 * (MIX_PART / LANES)];
    threadgroup float norms[MIX_PART / LANES];
    POSITION(group.z)
    mix_query(m, c, p, part, norms, group.x, tid, lane, groups);
}

// ---------------------------------------------------------------------
// The loop's gate. Four threads per value (see below).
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
    uint gain;      // in c, or n: e rows of rank
    uint forget;    // in c, or n: e rows of rank
    uint dst;
    uint narrow;
};

// The gate's g for every position of the batch: DOWN [norm(cur);
// norm(message)], `rank` floats, with DOWN's rows of 2 e in c. One SIMD
// group per row, run once for the whole batch: a row is read once however
// many positions there are. Neither norm is written anywhere: each is one
// factor for its half of the row, found here and added up as `norm_wide`
// adds it with eight SIMD groups, and the row's sum is added up as the
// product kernel for plain floats adds it. `e` is a multiple of 8.

struct DownParams {
    uint e;
    uint rank;
    uint cur;
    uint message;
    uint weight;    // in c, or n: rank rows of 2 e
    uint dst;       // in m: rank floats
    float eps;
    uint batch;
    uint narrow;
};

#define NORM_GROUPS 8
#define DOWN_TERMS 64

// A row takes a threadgroup of NORM_GROUPS SIMD groups (gpu.rs dispatches
// it so: DOWN_THREADS), which is how `norm_wide` lays out its threads, so
// each norm is added up exactly as there. The row's product is the plain
// floats' kernel's: lane l of a SIMD group adds up, one after another,
// the terms of runs l * 8, l * 8 + 256, ...; here the eight SIMD groups
// find those terms side by side, run k by group k % 8, and the first
// adds them up in that same order.
#define DOWN_THREADS (NORM_GROUPS * LANES)

// Row `row` of `p`, by the whole threadgroup.
static inline void down_row(device float *m,
                            device const float *c,
                            device const ushort *n,
                            constant DownParams &p,
                            constant Spread &sp,
                            threadgroup float *part,
                            threadgroup float *terms,
                            uint row,
                            uint tid,
                            ushort lane,
                            ushort sg) {
    device const float *w = c + p.weight + ulong(row) * 2 * p.e;
    device const ushort *w16 = n + p.weight + ulong(row) * 2 * p.e;
    const uint wide = 2 * p.e;
    const uint runs = (wide + LANES * 8 - 1) / (LANES * 8);
    for (uint b = 0; b < p.batch; b++) {
        device float *mine = m + ulong(b) * sp.step;
        device const float *cur = mine + p.cur;
        device const float *message = mine + p.message;
        float squares[2] = {0.0f, 0.0f};
        for (uint i = tid; i < p.e; i += DOWN_THREADS) {
            const float a = cur[i];
            const float v = message[i];
            squares[0] += a * a;
            squares[1] += v * v;
        }
        const float s0 = simd_sum(squares[0]);
        const float s1 = simd_sum(squares[1]);
        if (lane == 0) {
            part[sg] = s0;
            part[NORM_GROUPS + sg] = s1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale[2];
        for (uint half_of = 0; half_of < 2; half_of++) {
            float total = 0.0f;
            for (uint g = 0; g < NORM_GROUPS; g++) {
                total += part[half_of * NORM_GROUPS + g];
            }
            scale[half_of] = 1.0f / sqrt(total / float(p.e) + p.eps);
        }
        float sum = 0.0f;
        for (uint k0 = 0; k0 < runs; k0 += DOWN_TERMS) {
            const uint k1 = min(k0 + DOWN_TERMS, runs);
            for (uint k = k0 + sg; k < k1; k += NORM_GROUPS) {
                const uint i = lane * 8 + k * LANES * 8;
                if (i + 8 <= wide) {
                    const bool first = i < p.e;
                    device const float *x = first ? cur + i : message + (i - p.e);
                    const float by = first ? scale[0] : scale[1];
                    float4 lo, hi;
                    x8(x, lo, hi);
                    float4 w_lo, w_hi;
                    if (p.narrow != 0) {
                        w_lo = widened4(w16 + i);
                        w_hi = widened4(w16 + i + 4);
                    } else {
                        w_lo = float4(*(device const packed_float4 *)(w + i));
                        w_hi = float4(*(device const packed_float4 *)(w + i + 4));
                    }
                    terms[(k - k0) * LANES + lane] = dot(lo * by, w_lo) + dot(hi * by, w_hi);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                for (uint k = k0; k < k1; k++) {
                    if (lane * 8 + k * LANES * 8 + 8 <= wide) {
                        sum += terms[(k - k0) * LANES + lane];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg == 0) {
            const float total = simd_sum(sum);
            if (lane == 0) {
                mine[p.dst + row] = total;
            }
        }
    }
}

kernel void control_down(device float *m [[buffer(0)]],
                         device const float *c [[buffer(1)]],
                         device const ushort *n [[buffer(2)]],
                         constant DownParams &p [[buffer(4)]],
                         constant Spread &sp [[buffer(5)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[2 * NORM_GROUPS];
    threadgroup float terms[DOWN_TERMS * LANES];
    down_row(m, c, n, p, sp, part, terms, group.x, tid, lane, sg);
}

// The three gates on a layer's attention inputs, three runs of
// `control_down`, as one: the first's `rank` rows, then the second's, then
// the third's, a threadgroup each as there.

struct DownsParams {
    DownParams part[3];
};

kernel void control_downs(device float *m [[buffer(0)]],
                          device const float *c [[buffer(1)]],
                          device const ushort *n [[buffer(2)]],
                          constant DownsParams &p [[buffer(4)]],
                          constant Spread &sp [[buffer(5)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[2 * NORM_GROUPS];
    threadgroup float terms[DOWN_TERMS * LANES];
    const uint rank = p.part[0].rank;
    const uint which = group.x / rank;
    if (which >= 3) {
        return;
    }
    down_row(m, c, n, p.part[which], sp, part, terms, group.x % rank, tid, lane, sg);
}

// Four threads take each value (gpu.rs dispatches four times the
// threads asked for: CONTROL_SPLIT), each a quarter of the value's rows of
// gain and forget, so that a SIMD group reads eight whole rows one after
// another, and the four quarters are added up across the four lanes.
#define CONTROL_SPLIT 4

// Value `i`, by its four threads; `m` is the position's already.
static inline void control_value(device float *m,
                                 device const float *c,
                                 device const ushort *n,
                                 constant ControlParams &p,
                                 uint i,
                                 uint quarter) {
    const uint chunk = p.rank / CONTROL_SPLIT;
    const uint from = quarter * chunk;
    // The last quarter also takes what does not divide evenly.
    const uint to = quarter + 1 == CONTROL_SPLIT ? p.rank : from + chunk;
    float gain = 0.0f;
    float forget = 0.0f;
    device const float *g = m + p.g;
    if (p.narrow != 0) {
        device const ushort *gr = n + p.gain + ulong(i) * p.rank;
        device const ushort *fr = n + p.forget + ulong(i) * p.rank;
        uint r = from;
        for (; r + 4 <= to; r += 4) {
            const float4 gv = float4(*(device const packed_float4 *)(g + r));
            gain += dot(widened4(gr + r), gv);
            forget += dot(widened4(fr + r), gv);
        }
        for (; r < to; r++) {
            gain += widened(gr[r]) * g[r];
            forget += widened(fr[r]) * g[r];
        }
    } else {
        device const float *gr = c + p.gain + ulong(i) * p.rank;
        device const float *fr = c + p.forget + ulong(i) * p.rank;
        uint r = from;
        for (; r + 4 <= to; r += 4) {
            const float4 gv = float4(*(device const packed_float4 *)(g + r));
            gain += dot(float4(*(device const packed_float4 *)(gr + r)), gv);
            forget += dot(float4(*(device const packed_float4 *)(fr + r)), gv);
        }
        for (; r < to; r++) {
            gain += gr[r] * g[r];
            forget += fr[r] * g[r];
        }
    }
    gain += simd_shuffle_xor(gain, 1);
    forget += simd_shuffle_xor(forget, 1);
    gain += simd_shuffle_xor(gain, 2);
    forget += simd_shuffle_xor(forget, 2);
    if (quarter == 0) {
        const float cur = m[p.cur + i];
        m[p.dst + i] = (cur - tanh(forget) * cur) + tanh(gain) * m[p.message + i];
    }
}

kernel void control(device float *m [[buffer(0)]],
                    device const float *c [[buffer(1)]],
                    device const ushort *n [[buffer(2)]],
                    constant ControlParams &p [[buffer(4)]],
                    constant Spread &sp [[buffer(5)]],
                    uint3 at [[thread_position_in_grid]]) {
    const uint i = at.x / CONTROL_SPLIT;
    // A whole group of four leaves together, before the lanes are added.
    if (i >= p.e) {
        return;
    }
    POSITION(at.z)
    control_value(m, c, n, p, i, at.x % CONTROL_SPLIT);
}

// The gates on a layer's three attention inputs, three runs of `control`,
// as one: the first's values, then the second's, then the third's, four
// threads each as there. `e` is a multiple of 8, so no group of four
// straddles two of them.

struct ControlsParams {
    ControlParams part[3];
};

kernel void controls(device float *m [[buffer(0)]],
                     device const float *c [[buffer(1)]],
                     device const ushort *n [[buffer(2)]],
                     constant ControlsParams &p [[buffer(4)]],
                     constant Spread &sp [[buffer(5)]],
                     uint3 at [[thread_position_in_grid]]) {
    const uint e = p.part[0].e;
    const uint value = at.x / CONTROL_SPLIT;
    const uint which = value / e;
    if (which >= 3) {
        return;
    }
    POSITION(at.z)
    control_value(m, c, n, p.part[which], value % e, at.x % CONTROL_SPLIT);
}

// ---------------------------------------------------------------------
// The causal convolution over the last four inputs of each channel, with
// its residual. One thread per channel and position.
//
// The three inputs before a position's own are those of the positions
// before it: batch-mates' where there are that many, and otherwise the
// channel's history (buffer 2, three floats per channel, oldest first),
// which is what the batch found and is written here only for a batch of
// one position, whose history afterwards is what it read, moved on by
// its own input; a longer batch leaves that to `conv_keep`.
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
    uint batch;     // positions, for `conv_keep`
};

// One channel of position `b`, whose memory `m` is already.
static inline void conv_channel(device float *m,
                                device const float *c,
                                device float *history,
                                constant ConvParams &p,
                                constant Spread &sp,
                                uint ch,
                                uint b) {
    device float *cell = history + (p.history + ch) * 3;
    device const float *mine = m + p.src + ch;
    const float cur = mine[0];
    // Lag 3, 2, 1: from the batch when it reaches back that far.
    const float x0 = b >= 3 ? *(mine - 3 * ulong(sp.step)) : cell[b];
    const float x1 = b >= 2 ? *(mine - 2 * ulong(sp.step)) : cell[b + 1];
    const float x2 = b >= 1 ? *(mine - ulong(sp.step)) : cell[b + 2];
    const float4 x = float4(x0, x1, x2, cur);
    float sum = dot(x, float4(*(device const packed_float4 *)(c + p.weight + ch * 4)));
    if (p.taps != NONE) {
        const float4 t = float4(*(device const packed_float4 *)(m + p.taps + (ch / p.per_head) * 4));
        sum += dot(x.wzyx, t);
    }
    float out = (cur + sum) * p.scale;
    if (p.add != NONE) {
        out += m[p.add + ch];
    }
    m[p.dst + ch] = out;
    if (p.batch == 1) {
        cell[0] = x1;
        cell[1] = x2;
        cell[2] = cur;
    }
}

kernel void conv(device float *m [[buffer(0)]],
                 device const float *c [[buffer(1)]],
                 device float *history [[buffer(2)]],
                 constant ConvParams &p [[buffer(4)]],
                 constant Spread &sp [[buffer(5)]],
                 uint3 at [[thread_position_in_grid]]) {
    const uint ch = at.x;
    if (ch >= p.channels) {
        return;
    }
    POSITION(at.z)
    conv_channel(m, c, history, p, sp, ch, at.z);
}

// Two convolutions side by side, a layer's of k and of v, in one run: the
// first's channels, then the second's, each thread doing what `conv` does
// for its channel.
struct ConvPair {
    ConvParams part[2];
};

kernel void conv_pair(device float *m [[buffer(0)]],
                      device const float *c [[buffer(1)]],
                      device float *history [[buffer(2)]],
                      constant ConvPair &p [[buffer(4)]],
                      constant Spread &sp [[buffer(5)]],
                      uint3 at [[thread_position_in_grid]]) {
    uint ch = at.x;
    uint which = 0;
    if (ch >= p.part[0].channels) {
        ch -= p.part[0].channels;
        which = 1;
    }
    if (ch >= p.part[which].channels) {
        return;
    }
    POSITION(at.z)
    conv_channel(m, c, history, p.part[which], sp, ch, at.z);
}

// ---------------------------------------------------------------------
// `depth_mix` with the small steps next to it in the same run, for one
// position alone, whose steps then take a run each for very little work.
// Before the mix, where there is one query and so one threadgroup: the
// convolution whose output is the mix's last state, as `conv` does it
// (`conv.channels` 0 for none), and the norm of a block that starts there,
// one of the mix's states, as `norm_wide` does it (`block.src` NONE for
// none). After it: each query's output normalized as `norm_wide` does
// (`post[q].src` NONE for none). What one step writes the next reads only
// after a barrier on the whole threadgroup.

struct MixPlusParams {
    MixParams mix;
    ConvParams conv;
    NormParams block;
    NormParams post[3];
};

kernel void depth_mix_plus(device float *m [[buffer(0)]],
                           device const float *c [[buffer(1)]],
                           device float *history [[buffer(2)]],
                           constant MixPlusParams &p [[buffer(4)]],
                           constant Spread &sp [[buffer(5)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[8 * (MIX_PART / LANES)];
    threadgroup float norms[MIX_PART / LANES];
    const uint threads = uint(groups) * LANES;
    const uint q = group.x;
    if (q >= 3) {
        return;
    }
    if (p.conv.channels != 0) {
        for (uint ch = tid; ch < p.conv.channels; ch += threads) {
            conv_channel(m, c, history, p.conv, sp, ch, 0);
        }
    }
    if (p.block.src != NONE) {
        norm_as_wide(m, c, p.block, norms, tid, lane, threads);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    mix_query(m, c, p.mix, part, norms, q, tid, lane, groups);
    if (p.post[q].src != NONE) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        norm_as_wide(m, c, p.post[q], norms, tid, lane, threads);
    }
}

// The history after the batch: the last three inputs of each channel.
// One thread per channel, run once for a batch of several, after `conv`.
kernel void conv_keep(device const float *m [[buffer(0)]],
                      device float *history [[buffer(2)]],
                      constant ConvParams &p [[buffer(4)]],
                      constant Spread &sp [[buffer(5)]],
                      uint3 at [[thread_position_in_grid]]) {
    const uint ch = at.x;
    if (ch >= p.channels) {
        return;
    }
    device float *cell = history + (p.history + ch) * 3;
    const float3 old = float3(cell[0], cell[1], cell[2]);
    for (uint i = 0; i < 3; i++) {
        // The input 3 - i positions before the next one.
        const uint from = p.batch + i;
        cell[i] = from >= 3 ? m[ulong(from - 3) * sp.step + p.src + ch] : old[from];
    }
}

// ---------------------------------------------------------------------
// A position's keys and values join the cache, as halves. One thread
// per value and position; `pos` is the batch's first. Buffers 2 and 3 are the slot's key and value caches, `kv`
// halves per position.

struct StoreParams {
    uint kv;
    uint k;
    uint v;
    uint pos;
    uint cap;       // positions the caches have room for
};

kernel void store_kv(device const float *m [[buffer(0)]],
                     device half *keys [[buffer(2)]],
                     device half *values [[buffer(3)]],
                     constant StoreParams &p [[buffer(4)]],
                     constant Spread &sp [[buffer(5)]],
                     uint3 at [[thread_position_in_grid]]) {
    const uint i = at.x;
    if (i >= p.kv) {
        return;
    }
    POSITION(at.z)
    const ulong pos = p.pos + at.z;
    keys[pos * p.kv + i] = half(m[p.k + i]);
    values[ulong(i) * p.cap + pos] = half(m[p.v + i]);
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
//
// The whole batch's keys and values are in the cache before any of it
// attends, and each position sees the cache up to itself: from `window`
// positions back on a windowed layer, from the start on a full one. Each
// position has its own `heads * span` floats of the scratch buffer, a
// float for each cached position from `base` on, which is at or before
// the first position any of the batch sees; what a position does not see
// is left as zero weights.
//
// For a batch, the two products in this, queries with keys and weights
// with values, can be done a tile at a time by the kernel for batches
// (mm.metal) and are then left out here: `dot` says whether the scores
// are still to be computed, and `attend_gate` finishes the values.

struct AttendParams {
    uint d;         // values per head
    uint n_rel;
    uint extent;
    uint kv;        // halves per cached position
    uint share;     // query heads per cached head
    uint heads;
    uint pos;       // the batch's first position
    uint window;    // positions in view, or NONE for all of them
    uint q;         // in m: heads runs of d
    uint r;         // in m: heads runs of n_rel
    uint sinks;     // in m: one per head
    uint gate;      // in m: heads runs of d
    uint bias;      // in c: extent runs of n_rel
    uint dst;       // in m: heads runs of d
    float kq_scale;
    uint span;
    uint cap;       // positions the caches have room for
    uint base;      // the cached position the scratch starts at
    uint dot;       // 0 when the scratch holds kq_scale * q . K already
};

// The first cached position in view of `pos`.
static inline uint oldest_of(uint pos, uint window) {
    return window != NONE && pos + 1 > window ? pos + 1 - window : 0;
}

// The score of cached position `base + x` for head `h` of position `z`
// of the batch, whose memory `m` is already.
static inline void score_cell(device const float *m,
                              device const float *c,
                              device const half *keys,
                              device float *scratch,
                              constant AttendParams &p,
                              uint x,
                              uint h,
                              uint z) {
    const uint pos = p.pos + z;
    const uint p0 = p.base + x;
    if (p0 < oldest_of(pos, p.window) || p0 > pos || h >= p.heads) {
        return;
    }
    device float *cell = scratch + (ulong(z) * p.heads + h) * p.span + x;
    float score = *cell;
    if (p.dot != 0) {
        device const float *q = m + p.q + h * p.d;
        device const half *key = keys + ulong(p0) * p.kv + (h / p.share) * p.d;
        score = 0.0f;
        for (uint i = 0; i < p.d; i += 4) {
            score += dot(float4(*(device const packed_float4 *)(q + i)),
                         float4(*(device const packed_half4 *)(key + i)));
        }
        score *= p.kq_scale;
    }
    const uint distance = pos - p0;
    if (distance < p.extent) {
        device const float *b = c + p.bias + distance * p.n_rel;
        device const float *r = m + p.r + h * p.n_rel;
        for (uint i = 0; i < p.n_rel; i++) {
            score += b[i] * r[i];
        }
    }
    *cell = score - m[p.sinks + h];
}

// One thread per (cached position from `base`, head) and position.
kernel void attend_scores(device const float *m [[buffer(0)]],
                          device const float *c [[buffer(1)]],
                          device const half *keys [[buffer(2)]],
                          device float *scratch [[buffer(3)]],
                          constant AttendParams &p [[buffer(4)]],
                          constant Spread &sp [[buffer(5)]],
                          uint3 at [[thread_position_in_grid]]) {
    m += ulong(at.z) * sp.step;
    score_cell(m, c, keys, scratch, p, at.x, at.y, at.z);
}

// Head `h` of position `z`'s scores become softmax weights, by the whole
// threadgroup.
static inline void weights_row(device float *scratch,
                               constant AttendParams &p,
                               threadgroup float *part,
                               uint h,
                               uint z,
                               uint tid,
                               ushort lane,
                               ushort sg,
                               ushort groups) {
    const uint threads = uint(groups) * LANES;
    const uint pos = p.pos + z;
    const uint oldest = oldest_of(pos, p.window);
    const uint count = pos - oldest + 1;
    device float *all = scratch + (ulong(z) * p.heads + h) * p.span;
    device float *row = all + (oldest - p.base);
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
    // What this position does not see weighs nothing.
    for (uint i = tid; i < p.span; i += threads) {
        if (i < oldest - p.base || i > pos - p.base) {
            all[i] = 0.0f;
        }
    }
}

// One wide threadgroup per head and position: its scores become softmax
// weights.
kernel void attend_weights(device float *scratch [[buffer(2)]],
                           constant AttendParams &p [[buffer(4)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[WIDE_GROUPS];
    weights_row(scratch, p, part, group.x, group.z, tid, lane, sg, groups);
}

// Both, in one run: one wide threadgroup per head and position finds the
// scores of its row, a thread a cell as `attend_scores` finds each, and
// once they are all written makes them weights as `attend_weights` does.
kernel void attend_softmax(device const float *m [[buffer(0)]],
                           device const float *c [[buffer(1)]],
                           device const half *keys [[buffer(2)]],
                           device float *scratch [[buffer(3)]],
                           constant AttendParams &p [[buffer(4)]],
                           constant Spread &sp [[buffer(5)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[WIDE_GROUPS];
    const uint threads = uint(groups) * LANES;
    m += ulong(group.z) * sp.step;
    for (uint x = tid; x < p.span; x += threads) {
        score_cell(m, c, keys, scratch, p, x, group.x, group.z);
    }
    threadgroup_barrier(mem_flags::mem_device);
    weights_row(scratch, p, part, group.x, group.z, tid, lane, sg, groups);
}

// One SIMD group per (value index, head) and position: lane l adds up
// the cached positions l, l + 32, ..., so that a long view is thirty-two
// short sums and not one long one.
kernel void attend_values(device float *m [[buffer(0)]],
                          device const half *values [[buffer(2)]],
                          device const float *scratch [[buffer(3)]],
                          constant AttendParams &p [[buffer(4)]],
                          constant Spread &sp [[buffer(5)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x / p.d;
    const uint i = group.x % p.d;
    POSITION(group.z)
    const uint pos = p.pos + group.z;
    const uint oldest = oldest_of(pos, p.window);
    const uint count = pos - oldest + 1;
    device const float *weight = scratch + (ulong(group.z) * p.heads + h) * p.span + (oldest - p.base);
    device const half *value = values + ulong((h / p.share) * p.d + i) * p.cap + oldest;
    float sum = 0.0f;
    for (uint at = lane; at < count; at += LANES) {
        sum += weight[at] * float(value[at]);
    }
    const float total = simd_sum(sum);
    if (lane == 0) {
        const float gate = m[p.gate + h * p.d + i];
        m[p.dst + h * p.d + i] = total * (1.0f / (1.0f + exp(-gate)));
    }
}

// The averaged values, when the kernel for batches made them, times
// sigmoid(gate). One thread per value and position.
kernel void attend_gate(device float *m [[buffer(0)]],
                        constant AttendParams &p [[buffer(4)]],
                        constant Spread &sp [[buffer(5)]],
                        uint3 at [[thread_position_in_grid]]) {
    const uint i = at.x;
    if (i >= p.heads * p.d) {
        return;
    }
    POSITION(at.z)
    m[p.dst + i] *= 1.0f / (1.0f + exp(-m[p.gate + i]));
}

// ---------------------------------------------------------------------
// The output head's soft cap, in place: cap * tanh(x / cap). One thread
// per value of buffer 2.

struct CapParams {
    uint n;
    float cap;
};

kernel void softcap(device float *values [[buffer(2)]],
                    constant CapParams &p [[buffer(4)]],
                    uint3 at [[thread_position_in_grid]]) {
    if (at.x < p.n) {
        values[at.x] = tanh(values[at.x] * (1.0f / p.cap)) * p.cap;
    }
}

// ---------------------------------------------------------------------
// Routing. One threadgroup, a thread per expert: each finds its own place
// in the order. From the router's `n` logits in m: the `k` experts
// with the highest sigmoid + bias (ties to the lower index), written as
// uints, and their weights: the sigmoids, normalized to sum to `scale`.
//
// For one position alone it writes the job table of the product kernels
// too (see `bucket`, which does it for a batch): a job for each chosen
// expert, in the order chosen, in the table for the matvec kernels at
// `rows`, which has room for `jobs`, and none in the one at `tiles`.

struct TopkParams {
    uint n;
    uint k;
    uint logits;    // in m
    uint bias;      // in c, or NONE
    uint ids;       // in m, as uints
    uint weights;   // in m
    float scale;
    uint rows;      // in m, as uints, or NONE
    uint jobs;
    uint tiles;     // in m, as uints
};

#define MAX_EXPERTS 256

kernel void topk(device float *m [[buffer(0)]],
                 device const float *c [[buffer(1)]],
                 constant TopkParams &p [[buffer(4)]],
                 constant Spread &sp [[buffer(5)]],
                 uint3 group [[threadgroup_position_in_grid]],
                 uint e [[thread_index_in_threadgroup]]) {
    threadgroup float chosen[8];
    threadgroup float ranks[MAX_EXPERTS];
    POSITION(group.z)
    const bool real = e < p.n;
    const float prob = real ? 1.0f / (1.0f + exp(-m[p.logits + e])) : 0.0f;
    const float rank = p.bias != NONE && real ? prob + c[p.bias + e] : prob;
    if (real) {
        ranks[e] = rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // How many experts come before this one.
    uint place = 0;
    for (uint j = 0; j < p.n; j++) {
        const float other = ranks[j];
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
    if (p.rows != NONE) {
        device uint *u = (device uint *)m;
        if (e == 0) {
            u[p.rows] = min(p.k, p.n);
            u[p.tiles] = 0;
        }
        if (taken) {
            // One (position, slot) pair: this position's slot `place`.
            const uint list = p.rows + 1 + 3 * p.jobs + place;
            u[p.rows + 1 + 3 * place] = e;
            u[p.rows + 2 + 3 * place] = 1;
            u[p.rows + 3 + 3 * place] = list;
            u[list] = place;
        }
    }
}

// ---------------------------------------------------------------------
// The batch's expert work, grouped by expert, for the product kernels (see
// common.metal). One threadgroup for the whole batch, a thread per expert.
// From each position's `used` chosen experts, uints in its memory at
// `ids`, it writes two job tables in the first position's memory: one for
// the kernel that works a tile at a time, which pays off for an expert
// many positions chose, and one for the matvec kernels, for the rest. An
// expert with at least `tile_from` (position, slot) pairs has them in the
// first, split into jobs of up to `per`; any other expert in use is one
// job of the second. A table is how many jobs it has and then three uints
// for each, with room for `jobs` of them, and after it each job's list of
// position * used + slot, in order; jobs are in the experts' order.

struct BucketTable {
    uint at;        // in m, as uints
    uint jobs;      // the most there can be
};

struct BucketParams {
    uint n;         // experts
    uint used;
    uint batch;
    uint ids;       // in each position's m, as uints
    uint tile_from; // NONE: every expert goes to the matvec kernels
    uint per;       // the most pairs to a job of a tile
    BucketTable tiles;
    BucketTable rows;
};

kernel void bucket(device float *m [[buffer(0)]],
                   constant BucketParams &p [[buffer(4)]],
                   constant Spread &sp [[buffer(5)]],
                   uint e [[thread_index_in_threadgroup]]) {
    threadgroup uint counts[MAX_EXPERTS];
    device uint *u = (device uint *)m;
    uint mine = 0;
    if (e < p.n) {
        for (uint b = 0; b < p.batch; b++) {
            device const uint *ids = u + ulong(b) * sp.step + p.ids;
            for (uint s = 0; s < p.used; s++) {
                mine += uint(ids[s] == e);
            }
        }
    }
    if (e < MAX_EXPERTS) {
        counts[e] = mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // In each table: the jobs and the pairs of the experts before this
    // one, and all its jobs.
    uint2 rank = uint2(0), start = uint2(0), total = uint2(0);
    for (uint j = 0; j < p.n; j++) {
        const uint count = counts[j];
        const uint which = count >= p.tile_from ? 0 : 1;
        const uint jobs = count == 0 ? 0 : which == 0 ? (count - 1) / p.per + 1 : 1;
        if (j < e) {
            rank[which] += jobs;
            start[which] += count;
        }
        total[which] += jobs;
    }
    if (e == 0) {
        u[p.tiles.at] = total[0];
        u[p.rows.at] = total[1];
    }
    if (mine > 0) {
        const bool tiled = mine >= p.tile_from;
        device uint *table = u + (tiled ? p.tiles.at : p.rows.at);
        const uint lists = tiled ? p.tiles.at + 1 + 3 * p.tiles.jobs : p.rows.at + 1 + 3 * p.rows.jobs;
        const uint first = lists + (tiled ? start[0] : start[1]);
        const uint per = tiled ? p.per : mine;
        uint job = tiled ? rank[0] : rank[1];
        for (uint done = 0; done < mine; done += per, job++) {
            table[1 + 3 * job] = e;
            table[2 + 3 * job] = min(per, mine - done);
            table[3 + 3 * job] = first + done;
        }
        uint to = first;
        for (uint b = 0; b < p.batch; b++) {
            device const uint *ids = u + ulong(b) * sp.step + p.ids;
            for (uint s = 0; s < p.used; s++) {
                if (ids[s] == e) {
                    u[to++] = b * p.used + s;
                }
            }
        }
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
                 constant Spread &sp [[buffer(5)]],
                 uint3 grid [[thread_position_in_grid]]) {
    const uint at = grid.x;
    if (at >= p.experts * p.n_ff) {
        return;
    }
    POSITION(grid.z)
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
                         constant Spread &sp [[buffer(5)]],
                         uint3 grid [[thread_position_in_grid]]) {
    const uint at = grid.x;
    if (at >= p.width) {
        return;
    }
    POSITION(grid.z)
    float sum = 0.0f;
    for (uint e = 0; e < p.experts; e++) {
        sum += m[p.src + e * p.width + at] * m[p.weights + e];
    }
    m[p.dst + at] = sum;
}

// That sum, then the convolution that follows it, for one position alone:
// a thread per value does what `weighted_sum_at` and then `conv` do for
// it, and the convolution reads the sum this thread wrote. `p.conv.src` is
// `p.sum.dst`, and `p.sum.width` is `p.conv.channels`.

struct SumConvParams {
    SumParams sum;
    ConvParams conv;
};

kernel void weighted_sum_conv(device float *m [[buffer(0)]],
                              device const float *c [[buffer(1)]],
                              device float *history [[buffer(2)]],
                              constant SumConvParams &p [[buffer(4)]],
                              constant Spread &sp [[buffer(5)]],
                              uint3 grid [[thread_position_in_grid]]) {
    const uint at = grid.x;
    if (at >= p.sum.width) {
        return;
    }
    float sum = 0.0f;
    for (uint e = 0; e < p.sum.experts; e++) {
        sum += m[p.sum.src + e * p.sum.width + at] * m[p.sum.weights + e];
    }
    m[p.sum.dst + at] = sum;
    conv_channel(m, c, history, p.conv, sp, at, 0);
}
