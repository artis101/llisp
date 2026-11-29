// The vision encoder's steps that are not a product with a weight matrix
// (src/vision/device.rs runs them; src/vision/vit.rs is the definition of
// the arithmetic). The products, attention's included, are `mm.metal`'s.
//
// Every kernel works in two buffers of floats, as those of graph.metal do:
//
//   buffer 0  m, the image's working memory. Every intermediate lives
//             here at an offset the host chose.
//   buffer 1  c, the projector's small constants: norm gains and biases,
//             the products' biases, the LayerScale factors.
//   buffer 4  the kernel's parameters.
//
// Offsets are counted in floats, and NONE marks a constant that is not
// there. A kernel run one thread per value checks its index against the
// count in its parameters: the grid is rounded up to whole SIMD groups.

// ---------------------------------------------------------------------
// Sums and maxima over a threadgroup of up to VIT_GROUPS SIMD groups.

#define VIT_GROUPS 32

static inline float group_sum(float v, threadgroup float *part, ushort lane, ushort sg,
                              ushort groups) {
    v = simd_sum(v);
    if (lane == 0) {
        part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (ushort g = 0; g < groups; g++) {
        total += part[g];
    }
    // Not before every thread has read the parts.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

static inline float group_max(float v, threadgroup float *part, ushort lane, ushort sg,
                              ushort groups) {
    v = simd_max(v);
    if (lane == 0) {
        part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = -INFINITY;
    for (ushort g = 0; g < groups; g++) {
        top = max(top, part[g]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return top;
}

// ---------------------------------------------------------------------
// The exact GELU, 0.5 x (1 + erf(x / sqrt 2)).
//
// 1 - erf(z) for z >= 0 is Numerical Recipes' Chebyshev fit (erfcc),
// within 1.2e-7 of it relative to the value, evaluated here in single
// precision: the processor's path evaluates the same fit in double
// precision, so the two differ by the rounding of the evaluation, a few
// parts in 1e7 of 1 + erf.

static inline float vit_erfc(float z) {
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float poly = -z * z - 1.26551223f
        + t * (1.00002368f
        + t * (0.37409196f
        + t * (0.09678418f
        + t * (-0.18628806f
        + t * (0.27886807f
        + t * (-1.13520398f
        + t * (1.48851587f
        + t * (-0.82215223f
        + t * 0.17087277f))))))));
    return t * exp(poly);
}

static inline float gelu_erf(float x) {
    const float z = x * M_SQRT1_2_F;
    const float one_plus_erf = z >= 0.0f ? 2.0f - vit_erfc(z) : vit_erfc(-z);
    return 0.5f * x * one_plus_erf;
}

// ---------------------------------------------------------------------
// LayerNorm of rows of `width` values, then the gain and bias: one
// threadgroup per row. The mean first, then the mean square of each
// value less the mean. `src` and `dst` may be the same.

struct VitNormParams {
    uint src;
    uint dst;
    uint width;
    uint gain;
    uint bias;
    float eps;
};

kernel void vit_norm(device float *m [[buffer(0)]],
                     device const float *c [[buffer(1)]],
                     constant VitNormParams &p [[buffer(4)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[VIT_GROUPS];
    const uint threads = uint(groups) * LANES;
    device const float *x = m + p.src + ulong(group.x) * p.width;
    device float *y = m + p.dst + ulong(group.x) * p.width;
    float sum = 0.0f;
    for (uint i = tid; i < p.width; i += threads) {
        sum += x[i];
    }
    const float mean = group_sum(sum, part, lane, sg, groups) / float(p.width);
    float sum2 = 0.0f;
    for (uint i = tid; i < p.width; i += threads) {
        const float d = x[i] - mean;
        sum2 += d * d;
    }
    const float variance = group_sum(sum2, part, lane, sg, groups) / float(p.width);
    const float scale = 1.0f / sqrt(variance + p.eps);
    for (uint i = tid; i < p.width; i += threads) {
        y[i] = ((x[i] - mean) * scale) * c[p.gain + i] + c[p.bias + i];
    }
}

// ---------------------------------------------------------------------
// `count` values at `at`, rows of `width`, in place: plus the bias (one
// constant per value of a row) when there is one, then GELU when `gelu`
// is not 0. One thread per value.

struct VitBiasParams {
    uint at;
    uint count;
    uint width;
    uint bias;
    uint gelu;
};

kernel void vit_bias(device float *m [[buffer(0)]],
                     device const float *c [[buffer(1)]],
                     constant VitBiasParams &p [[buffer(4)]],
                     uint3 position [[thread_position_in_grid]]) {
    const uint i = position.x;
    if (i >= p.count) {
        return;
    }
    float v = m[p.at + i];
    if (p.bias != NONE) {
        v += c[p.bias + i % p.width];
    }
    if (p.gelu != 0) {
        v = gelu_erf(v);
    }
    m[p.at + i] = v;
}

// ---------------------------------------------------------------------
// m[dst + i] += (m[src + i] + bias) * gain for `count` values in rows of
// `width`: the LayerScale residual, with the bias of the product before
// it. Without a bias or a gain (NONE) that part is left out. One thread
// per value.

struct VitAddParams {
    uint dst;
    uint src;
    uint count;
    uint width;
    uint bias;
    uint gain;
};

kernel void vit_add(device float *m [[buffer(0)]],
                    device const float *c [[buffer(1)]],
                    constant VitAddParams &p [[buffer(4)]],
                    uint3 position [[thread_position_in_grid]]) {
    const uint i = position.x;
    if (i >= p.count) {
        return;
    }
    float v = m[p.src + i];
    if (p.bias != NONE) {
        v += c[p.bias + i % p.width];
    }
    if (p.gain != NONE) {
        v *= c[p.gain + i % p.width];
    }
    m[p.dst + i] += v;
}

// ---------------------------------------------------------------------
// From the products of Q, K and V (each position's three `e` values one
// after another at `qkv`), the inputs of attention's products: the
// biases added, Q and K rotated, and laid out as the products read them.
//
//   q   each position's rotated queries, heads side by side (`e` floats)
//   k   each head's rotated keys, position after position (`n_pad` of `d`)
//   vt  each head's values transposed: `d` rows of `n_pad` positions
//
// Positions `n` to `n_pad` of `k` and `vt` are zeroed. The rotation is
// the 2D RoPE: adjacent pairs, the first half of a head by the `x`
// angles, the second by the `y` ones, whose cosines and sines are in the
// table at `table`, per position `[cos_x, sin_x, cos_y, sin_y]`, `d / 4`
// each.
//
// Dispatched as a plane of `d / 2` by `n_pad * heads` threads: one pair
// of one head of one position each.

struct VitRopeParams {
    uint qkv;
    uint bias;
    uint table;
    uint q;
    uint k;
    uint vt;
    uint n;
    uint n_pad;
    uint e;
    uint d;
};

kernel void vit_rope(device float *m [[buffer(0)]],
                     device const float *c [[buffer(1)]],
                     constant VitRopeParams &p [[buffer(4)]],
                     uint3 position [[thread_position_in_grid]]) {
    const uint heads = p.e / p.d;
    const uint i = position.x;
    if (i >= p.d / 2 || position.y >= p.n_pad * heads) {
        return;
    }
    const uint s = position.y / heads;
    const uint h = position.y % heads;
    device float *k = m + p.k + (ulong(h) * p.n_pad + s) * p.d + 2 * i;
    device float *v = m + p.vt + (ulong(h) * p.d + 2 * i) * p.n_pad + s;
    if (s >= p.n) {
        k[0] = 0.0f;
        k[1] = 0.0f;
        v[0] = 0.0f;
        v[p.n_pad] = 0.0f;
        return;
    }
    const uint col = h * p.d + 2 * i;
    device const float *row = m + p.qkv + ulong(s) * 3 * p.e;
    const uint pairs = p.d / 4;
    device const float *t = m + p.table + ulong(s) * p.d + (i / pairs) * 2 * pairs;
    const float cs = t[i % pairs];
    const float sn = t[pairs + i % pairs];

    const float q0 = row[col] + c[p.bias + col];
    const float q1 = row[col + 1] + c[p.bias + col + 1];
    device float *q = m + p.q + ulong(s) * p.e + col;
    q[0] = q0 * cs - q1 * sn;
    q[1] = q0 * sn + q1 * cs;

    const float k0 = row[p.e + col] + c[p.bias + p.e + col];
    const float k1 = row[p.e + col + 1] + c[p.bias + p.e + col + 1];
    k[0] = k0 * cs - k1 * sn;
    k[1] = k0 * sn + k1 * cs;

    v[0] = row[2 * p.e + col] + c[p.bias + 2 * p.e + col];
    v[p.n_pad] = row[2 * p.e + col + 1] + c[p.bias + 2 * p.e + col + 1];
}

// ---------------------------------------------------------------------
// Softmax of rows of attention scores, in place: one threadgroup per row
// of `stride` floats at `at`, of which the first `n` are scores and the
// rest padding, which is set to 0.

struct VitSoftmaxParams {
    uint at;
    uint n;
    uint stride;
};

kernel void vit_softmax(device float *m [[buffer(0)]],
                        constant VitSoftmaxParams &p [[buffer(4)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float part[VIT_GROUPS];
    const uint threads = uint(groups) * LANES;
    device float *row = m + p.at + ulong(group.x) * p.stride;
    float top = -INFINITY;
    for (uint i = tid; i < p.n; i += threads) {
        top = max(top, row[i]);
    }
    top = group_max(top, part, lane, sg, groups);
    float sum = 0.0f;
    for (uint i = tid; i < p.n; i += threads) {
        const float v = exp(row[i] - top);
        row[i] = v;
        sum += v;
    }
    const float inv = 1.0f / group_sum(sum, part, lane, sg, groups);
    for (uint i = tid; i < p.n; i += threads) {
        row[i] *= inv;
    }
    for (uint i = p.n + tid; i < p.stride; i += threads) {
        row[i] = 0.0f;
    }
}

// ---------------------------------------------------------------------
// The 2x2 merge: the class token dropped, each 2x2 group of patches of the
// `gw` wide grid becomes one row of four, top-left, top-right,
// bottom-left, bottom-right. `count` floats are written at `dst`; `src`
// is the class token's row. One thread per value.

struct VitMergeParams {
    uint src;
    uint dst;
    uint gw;
    uint e;
    uint count;
};

kernel void vit_merge(device float *m [[buffer(0)]],
                      constant VitMergeParams &p [[buffer(4)]],
                      uint3 position [[thread_position_in_grid]]) {
    const uint at = position.x;
    if (at >= p.count) {
        return;
    }
    const uint row = at / (4 * p.e);
    const uint part = (at / p.e) % 4;
    const uint i = at % p.e;
    const uint mw = p.gw / 2;
    const uint patch = (2 * (row / mw) + part / 2) * p.gw + 2 * (row % mw) + part % 2;
    m[p.dst + at] = m[p.src + ulong(1 + patch) * p.e + i];
}
