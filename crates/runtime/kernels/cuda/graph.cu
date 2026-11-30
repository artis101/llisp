// The steps of a position that are not a product with a weight matrix:
// the CUDA side of kernels/gpu/graph.metal, kernel for kernel, with the
// same names, parameters and arithmetic. Together with the matvec kernels
// they are the whole graph, so that a position is one stream of launches
// and never returns to the processor.
//
// Every kernel takes the same six arguments, in this order:
//
//   m      the position's working memory. Every intermediate vector lives
//          here at an offset the host chose.
//   c      the model's small constants: norm gains, clips, queries,
//          convolution weights, the relative-position tables.
//   two of the kernel's own extras (unused ones are given as null)
//   p      the kernel's parameters, by value
//   step   floats from one position's working memory to the next
//
// Offsets in a kernel's parameters are counted in floats. NONE marks an
// input that is not there.
//
// A batch of positions goes through each step together. Every position
// has its own working memory with the same layout, `step` floats after
// the one before, and the grid's third dimension is the position within
// the batch: a kernel moves `m` to its position's memory first, and from
// there on is written for one position. What positions share, and what
// one takes from those before it, is said at each kernel.
//
// How the host spreads a kernel (see `Grid` in cuda.rs): over blocks of
// one warp, a block per item; over wide blocks of several warps, a block
// per item; or over blocks of 64 threads, a thread per item, where a
// thread finds its item as blockIdx.x * blockDim.x + threadIdx.x and the
// second index, for a plane, as blockIdx.y.

#define POSITION(z) m += (ulong)(z) * step;

#define INFINITY_F __int_as_float(0x7f800000)

// This thread's index along the first dimension, for the kernels that work
// one value a thread.
#define FLAT_X (blockIdx.x * blockDim.x + threadIdx.x)

// ---------------------------------------------------------------------
// Normalize rows. One block of a warp per row of `n` values.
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

// Row `row` of `p`, by one warp; `m` is the position's already.
static __device__ __forceinline__ void norm_row(float *m, const float *c, NormParams p, uint row,
                                                uint lane) {
    const uint at = row * p.n;
    float sum = 0.0f;
    for (uint i = lane; i < p.n; i += LANES) {
        float v = m[p.src + at + i];
        if (p.pre != NONE) {
            v *= c[p.pre + at + i];
        }
        sum += v * v;
    }
    const float total = warp_sum(sum);
    const float scale = p.mode == 0
        ? 1.0f / sqrtf(total / (float)p.n + p.eps)
        : (1.0f / fmaxf(sqrtf(total), p.eps)) * p.eps;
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

extern "C" __global__ void norm_rows(float *m, const float *c, const float *, const float *,
                                     NormParams p, uint step) {
    POSITION(blockIdx.z)
    norm_row(m, c, p, blockIdx.x, threadIdx.x);
}

// The per-head norms of a layer's q, k, v and rel, four runs of
// `norm_rows`, as one: a warp for each row of any of them, which does for
// it what `norm_rows` does. The rows of k and v, once normalized, also
// join the cache as `store_kv` puts them there (the two extras), so that a
// layer takes one run for all of it and not five.

struct HeadsParams {
    NormParams part[4];     // q, k, v, rel
    uint kv;                // the rows of k, and of v, are kv floats
    uint pos;               // the batch's first position
    uint cap;               // positions the caches have room for
};

extern "C" __global__ void head_norms(float *m, const float *c, __half *keys, __half *values,
                                      HeadsParams p, uint step) {
    POSITION(blockIdx.z)
    const uint lane = threadIdx.x;
    // Which part the row is in: a choice of whole structs, not an index
    // into the parameters, which would copy them to local memory first.
    uint row = blockIdx.x;
    uint which = 0;
    NormParams part = p.part[0];
    if (row >= part.rows) {
        row -= part.rows;
        which = 1;
        part = p.part[1];
        if (row >= part.rows) {
            row -= part.rows;
            which = 2;
            part = p.part[2];
            if (row >= part.rows) {
                row -= part.rows;
                which = 3;
                part = p.part[3];
            }
        }
    }
    if (row >= part.rows) {
        return;
    }
    norm_row(m, c, part, row, lane);
    if (which == 1 || which == 2) {
        // What this lane just wrote, as halves: the floats `store_kv`
        // would read.
        const ulong pos = p.pos + blockIdx.z;
        const uint at = row * part.n;
        for (uint i = lane; i < part.n; i += LANES) {
            const __half h = __float2half(m[part.dst + at + i]);
            if (which == 1) {
                keys[pos * p.kv + at + i] = h;
            } else {
                values[(ulong)(at + i) * p.cap + pos] = h;
            }
        }
    }
}

// The same for one long row, spread over a whole block: a warp can only
// add up its own 32 lanes, so each writes its part to memory the block
// shares and every thread adds the parts.

#define WIDE_GROUPS 16

// What one thread reads of a long vector at once: the values tid, tid +
// threads, ..., up to SPREAD of them. A loop over them that reads one
// and then waits for it waits for every read in turn, and a read from
// memory takes about a microsecond here; reads issued together are
// waited for once. Sums are still added up in the loop's order.
#define SPREAD 12


// The row of `p`, by the whole block; `m` is the position's already.
static __device__ __forceinline__ void norm_long(float *m, const float *c, NormParams p,
                                                 float *part) {
    const uint tid = threadIdx.x;
    const uint lane = tid % LANES;
    const uint sg = tid / LANES;
    const uint groups = blockDim.x / LANES;
    const uint threads = blockDim.x;
    // A row of at most SPREAD values a thread is read once, all at once.
    const bool held = p.n <= SPREAD * threads;
    float v[SPREAD];
    float sum = 0.0f;
    if (held) {
        #pragma unroll
        for (uint k = 0; k < SPREAD; k++) {
            const uint i = tid + k * threads;
            v[k] = i < p.n ? m[p.src + i] : 0.0f;
            if (p.pre != NONE && i < p.n) {
                v[k] *= c[p.pre + i];
            }
        }
        #pragma unroll
        for (uint k = 0; k < SPREAD; k++) {
            if (tid + k * threads < p.n) {
                sum += v[k] * v[k];
            }
        }
    } else {
        for (uint i = tid; i < p.n; i += threads) {
            float v = m[p.src + i];
            if (p.pre != NONE) {
                v *= c[p.pre + i];
            }
            sum += v * v;
        }
    }
    const float mine = warp_sum(sum);
    if (lane == 0) {
        part[sg] = mine;
    }
    __syncthreads();
    float total = 0.0f;
    for (uint g = 0; g < groups; g++) {
        total += part[g];
    }
    const float scale = p.mode == 0
        ? 1.0f / sqrtf(total / (float)p.n + p.eps)
        : (1.0f / fmaxf(sqrtf(total), p.eps)) * p.eps;
    if (held) {
        #pragma unroll
        for (uint k = 0; k < SPREAD; k++) {
            const uint i = tid + k * threads;
            if (i < p.n) {
                float out = v[k] * scale;
                if (p.post != NONE) {
                    out *= c[p.post + i];
                }
                m[p.dst + i] = out;
            }
        }
        return;
    }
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

extern "C" __global__ void norm_wide(float *m, const float *c, const float *, const float *,
                                     NormParams p, uint step) {
    __shared__ float part[WIDE_GROUPS];
    POSITION(blockIdx.z)
    norm_long(m, c, p, part);
}

// Up to three long rows at once, the three inputs of a layer's attention:
// a block for each, which does what `norm_wide` does for it, with as many
// threads.

struct WidesParams {
    NormParams part[3];
};

extern "C" __global__ void norm_wides(float *m, const float *c, const float *, const float *,
                                      WidesParams p, uint step) {
    __shared__ float part[WIDE_GROUPS];
    const uint which = blockIdx.x;
    if (which >= 3) {
        return;
    }
    POSITION(blockIdx.z)
    norm_long(m, c, which == 0 ? p.part[0] : which == 1 ? p.part[1] : p.part[2], part);
}

// ---------------------------------------------------------------------
// Attention over depth. One wide block per query. Each of up to 8 states
// is `e` floats in m, normalized already but for the last, which is
// normalized here, as `norm_wide` would (mode 0, with `eps`, spread over
// as many threads); the output for query q is the states averaged with
// weights softmax(state . query / sqrt(e)).

struct MixParams {
    uint e;
    uint states;
    uint queries;   // how many, one block each
    uint query;     // in c: `queries` runs of e
    uint dst;       // in m: `queries` runs of e
    uint state[8];  // in m
    float eps;
};

// Up to eight states of up to SPREAD values a thread are read all at once
// and kept; a longer state is read as it is needed.
static __device__ __forceinline__ void depth_mix_held(float *m, const float *c, MixParams p,
                                                      float *part, uint q) {
    const uint tid = threadIdx.x;
    const uint lane = tid % LANES;
    const uint sg = tid / LANES;
    const uint groups = blockDim.x / LANES;
    const uint threads = blockDim.x;
    const float *query = c + p.query + q * p.e;
    const uint last = p.states - 1;
    float v[8][SPREAD];
    float qv[SPREAD];
    #pragma unroll
    for (uint s = 0; s < 8; s++) {
        #pragma unroll
        for (uint k = 0; k < SPREAD; k++) {
            const uint i = tid + k * threads;
            v[s][k] = s < p.states && i < p.e ? m[p.state[s] + i] : 0.0f;
        }
    }
    #pragma unroll
    for (uint k = 0; k < SPREAD; k++) {
        const uint i = tid + k * threads;
        qv[k] = i < p.e ? query[i] : 0.0f;
    }
    // The last state's norm, added up as `norm_wide` adds it.
    float square = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8; s++) {
        if (s == last) {
            #pragma unroll
            for (uint k = 0; k < SPREAD; k++) {
                if (tid + k * threads < p.e) {
                    square += v[s][k] * v[s][k];
                }
            }
        }
    }
    const float squares = warp_sum(square);
    if (lane == 0) {
        part[sg] = squares;
    }
    __syncthreads();
    float whole = 0.0f;
    for (uint g = 0; g < groups; g++) {
        whole += part[g];
    }
    const float norm = 1.0f / sqrtf(whole / (float)p.e + p.eps);
    __syncthreads();
    #pragma unroll
    for (uint s = 0; s < 8; s++) {
        if (s < p.states) {
            float sum = 0.0f;
            #pragma unroll
            for (uint k = 0; k < SPREAD; k++) {
                if (tid + k * threads < p.e) {
                    sum += (s == last ? v[s][k] * norm : v[s][k]) * qv[k];
                }
            }
            const float mine = warp_sum(sum);
            if (lane == 0) {
                part[s * WIDE_GROUPS + sg] = mine;
            }
        }
    }
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)p.e);
    float score[8];
    float top = -INFINITY_F;
    for (uint s = 0; s < p.states; s++) {
        float sum = 0.0f;
        for (uint g = 0; g < groups; g++) {
            sum += part[s * WIDE_GROUPS + g];
        }
        score[s] = sum * scale;
        top = fmaxf(top, score[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < p.states; s++) {
        score[s] = expf(score[s] - top);
        total += score[s];
    }
    const float inv = 1.0f / total;
    #pragma unroll
    for (uint k = 0; k < SPREAD; k++) {
        const uint i = tid + k * threads;
        if (i < p.e) {
            float out = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8; s++) {
                if (s < p.states) {
                    out += score[s] * inv * (s == last ? v[s][k] * norm : v[s][k]);
                }
            }
            m[p.dst + q * p.e + i] = out;
        }
    }
}

// Query `q`, by the whole block; `m` is the position's already.
static __device__ __forceinline__ void mix_query(float *m, const float *c, MixParams p,
                                                 float *part, uint q) {
    if (p.e <= SPREAD * blockDim.x) {
        depth_mix_held(m, c, p, part, q);
        return;
    }
    const uint tid = threadIdx.x;
    const uint lane = tid % LANES;
    const uint sg = tid / LANES;
    const uint groups = blockDim.x / LANES;
    const uint threads = blockDim.x;
    const float *query = c + p.query + q * p.e;
    // The last state's norm, added up as `norm_wide` adds it.
    const uint last = p.states - 1;
    float square = 0.0f;
    for (uint i = tid; i < p.e; i += threads) {
        const float v = m[p.state[last] + i];
        square += v * v;
    }
    const float squares = warp_sum(square);
    if (lane == 0) {
        part[sg] = squares;
    }
    __syncthreads();
    float whole = 0.0f;
    for (uint g = 0; g < groups; g++) {
        whole += part[g];
    }
    const float norm = 1.0f / sqrtf(whole / (float)p.e + p.eps);
    __syncthreads();
    for (uint s = 0; s < p.states; s++) {
        float sum = 0.0f;
        for (uint i = tid; i < p.e; i += threads) {
            const float v = m[p.state[s] + i];
            sum += (s == last ? v * norm : v) * query[i];
        }
        const float mine = warp_sum(sum);
        if (lane == 0) {
            part[s * WIDE_GROUPS + sg] = mine;
        }
    }
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)p.e);
    float score[8];
    float top = -INFINITY_F;
    for (uint s = 0; s < p.states; s++) {
        float sum = 0.0f;
        for (uint g = 0; g < groups; g++) {
            sum += part[s * WIDE_GROUPS + g];
        }
        score[s] = sum * scale;
        top = fmaxf(top, score[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < p.states; s++) {
        score[s] = expf(score[s] - top);
        total += score[s];
    }
    const float inv = 1.0f / total;
    for (uint i = tid; i < p.e; i += threads) {
        float out = 0.0f;
        for (uint s = 0; s < p.states; s++) {
            const float v = m[p.state[s] + i];
            out += score[s] * inv * (s == last ? v * norm : v);
        }
        m[p.dst + q * p.e + i] = out;
    }
}

extern "C" __global__ void depth_mix(float *m, const float *c, const float *, const float *,
                                     MixParams p, uint step) {
    __shared__ float part[8 * WIDE_GROUPS];
    POSITION(blockIdx.z)
    mix_query(m, c, p, part, blockIdx.x);
}

// ---------------------------------------------------------------------
// The loop's gate. One thread per value. With `narrow`, its matrices
// (and DOWN's, for `control_down`) are BF16 in the first extra, `n`,
// counted in halves; otherwise plain floats in c.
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
    uint narrow;    // gain and forget are in n, as BF16
};

// The gate's g for every position of the batch: DOWN [norm(cur);
// norm(message)], `rank` floats, with DOWN's rows of 2 e in c or n. One block
// per row, run once for the whole batch: a row is read once
// however many positions there are. Neither norm is written anywhere:
// each is one factor for its half of the row, found here and added up as
// `norm_wide` adds it with eight warps, and the row's sum is added up as
// `matvec_f32` adds it, four values at a time. `e` is a multiple of 8.

struct DownParams {
    uint e;
    uint rank;
    uint cur;
    uint message;
    uint weight;    // in c, or n: rank rows of 2 e
    uint dst;       // in m: rank floats
    float eps;
    uint batch;
    uint narrow;    // the weights are in n, as BF16
};

#define NORM_GROUPS 8

// cuda.rs runs it as blocks of DOWN_WARPS warps (eight would not fit a
// row's blocks on the device at once): warp g finds the parts of both
// norms that the one-warp loop finds at its steps g and g + DOWN_WARPS,
// and the first warp adds them up in the same order and finds the row.
#define DOWN_WARPS 4

// Row `row` of `p`, by the whole block.
static __device__ __forceinline__ void down_row(float *m, const float *c, const ushort *n,
                                                DownParams p, uint step, float (*part)[NORM_GROUPS],
                                                uint row) {
    const uint lane = threadIdx.x % LANES;
    const uint g = threadIdx.x / LANES;
    const float *w = c + p.weight + (ulong)row * 2 * p.e;
    const ushort *w16 = n + p.weight + (ulong)row * 2 * p.e;
    for (uint b = 0; b < p.batch; b++) {
        float *mine = m + (ulong)b * step;
        for (uint at = g; at < 2 * NORM_GROUPS; at += DOWN_WARPS) {
            const uint half_of = at / NORM_GROUPS, group = at % NORM_GROUPS;
            const float *src = mine + (half_of == 0 ? p.cur : p.message);
            float sum = 0.0f;
            for (uint i = group * LANES + lane; i < p.e; i += NORM_GROUPS * LANES) {
                const float v = src[i];
                sum += v * v;
            }
            const float mine_part = warp_sum(sum);
            if (lane == 0) {
                part[half_of][group] = mine_part;
            }
        }
        __syncthreads();
        if (g == 0) {
            float scale[2];
            for (uint half_of = 0; half_of < 2; half_of++) {
                float total = 0.0f;
                for (uint k = 0; k < NORM_GROUPS; k++) {
                    total += part[half_of][k];
                }
                scale[half_of] = 1.0f / sqrtf(total / (float)p.e + p.eps);
            }
            float sum = 0.0f;
            const uint fours = 2 * p.e / 4;
            uint u = lane;
            // Four steps' reads at a time, then the steps in order.
            for (; u + 3 * LANES < fours; u += 4 * LANES) {
                float4 wv[4], xv[4];
                #pragma unroll
                for (uint k = 0; k < 4; k++) {
                    const uint i = 4 * (u + k * LANES);
                    const bool first = i < p.e;
                    const float *x = first ? mine + p.cur + i : mine + p.message + (i - p.e);
                    wv[k] = p.narrow != 0 ? widened4(w16 + i) : x4(w + i);
                    xv[k] = x4(x) * (first ? scale[0] : scale[1]);
                }
                #pragma unroll
                for (uint k = 0; k < 4; k++) {
                    sum += dot(wv[k], xv[k]);
                }
            }
            for (; u < fours; u += LANES) {
                const uint i = 4 * u;
                const bool first = i < p.e;
                const float *x = first ? mine + p.cur + i : mine + p.message + (i - p.e);
                const float by = first ? scale[0] : scale[1];
                const float4 weights = p.narrow != 0 ? widened4(w16 + i) : x4(w + i);
                sum += dot(weights, x4(x) * by);
            }
            const float total = warp_sum(sum);
            if (lane == 0) {
                mine[p.dst + row] = total;
            }
        }
        // The parts are not to be overwritten before they are added up.
        __syncthreads();
    }
}

extern "C" __global__ void control_down(float *m, const float *c, const ushort *n, const float *,
                                        DownParams p, uint step) {
    __shared__ float part[2][NORM_GROUPS];
    down_row(m, c, n, p, step, part, blockIdx.x);
}

// The three gates on a layer's attention inputs, three runs of
// `control_down`, as one: the first's `rank` rows, then the second's, then
// the third's, a block each as there.

struct DownsParams {
    DownParams part[3];
};

extern "C" __global__ void control_downs(float *m, const float *c, const ushort *n, const float *,
                                         DownsParams p, uint step) {
    __shared__ float part[2][NORM_GROUPS];
    const uint rank = p.part[0].rank;
    const uint which = blockIdx.x / rank;
    if (which >= 3) {
        return;
    }
    const DownParams mine = which == 0 ? p.part[0] : which == 1 ? p.part[1] : p.part[2];
    down_row(m, c, n, mine, step, part, blockIdx.x % rank);
}

// Most a block of `control` stages: its rows of both BF16 matrices, read
// in whole lines, as floats a row and one apart (so that thread t reading
// its row's value r never queues behind another for a bank).
#define CONTROL_RANK 64
#define CONTROL_THREADS 64

// The memory a block of `control` shares.
struct ControlStage {
    float staged[2][CONTROL_THREADS][CONTROL_RANK + 1];
    float gs[CONTROL_RANK];
};

// The values of block `block` of `p`; `m` is the position's already.
static __device__ __forceinline__ void control_block(float *m, const float *c, const ushort *n,
                                                     ControlParams p, ControlStage &stage,
                                                     uint block) {
    float (*staged)[CONTROL_THREADS][CONTROL_RANK + 1] = stage.staged;
    float *gs = stage.gs;
    const uint i = block * blockDim.x + threadIdx.x;
    const bool staging = p.narrow != 0 && p.rank <= CONTROL_RANK && blockDim.x == CONTROL_THREADS;
    if (staging) {
        // The block's rows are one run of rows * rank halves in each.
        const uint first = block * CONTROL_THREADS;
        const uint rows = min((uint)CONTROL_THREADS, p.e - first);
        const ushort *gain = n + p.gain + first * p.rank;
        const ushort *forget = n + p.forget + first * p.rank;
        if (p.rank == CONTROL_RANK && rows == CONTROL_THREADS
            && (((size_t)gain | (size_t)forget) & 15) == 0) {
            // A full block: eight halves to a read, every read at once.
            const uint4 *g8 = (const uint4 *)gain, *f8 = (const uint4 *)forget;
            uint4 a[8], b[8];
            #pragma unroll
            for (uint j = 0; j < 8; j++) {
                a[j] = g8[threadIdx.x + j * CONTROL_THREADS];
                b[j] = f8[threadIdx.x + j * CONTROL_THREADS];
            }
            #pragma unroll
            for (uint j = 0; j < 8; j++) {
                const uint k = 8 * (threadIdx.x + j * CONTROL_THREADS);
                float *to_a = &staged[0][k / CONTROL_RANK][k % CONTROL_RANK];
                float *to_b = &staged[1][k / CONTROL_RANK][k % CONTROL_RANK];
                const uint wa[4] = {a[j].x, a[j].y, a[j].z, a[j].w};
                const uint wb[4] = {b[j].x, b[j].y, b[j].z, b[j].w};
                #pragma unroll
                for (uint h = 0; h < 4; h++) {
                    to_a[2 * h] = __uint_as_float(wa[h] << 16);
                    to_a[2 * h + 1] = __uint_as_float(wa[h] & 0xffff0000u);
                    to_b[2 * h] = __uint_as_float(wb[h] << 16);
                    to_b[2 * h + 1] = __uint_as_float(wb[h] & 0xffff0000u);
                }
            }
        } else {
            for (uint k = threadIdx.x; k < rows * p.rank; k += CONTROL_THREADS) {
                staged[0][k / p.rank][k % p.rank] = widened(gain[k]);
                staged[1][k / p.rank][k % p.rank] = widened(forget[k]);
            }
        }
        for (uint r = threadIdx.x; r < p.rank; r += CONTROL_THREADS) {
            gs[r] = m[p.g + r];
        }
        __syncthreads();
    }
    if (i >= p.e) {
        return;
    }
    float gain = 0.0f;
    float forget = 0.0f;
    if (staging) {
        const uint t = threadIdx.x;
        for (uint r = 0; r < p.rank; r++) {
            const float g = gs[r];
            gain += staged[0][t][r] * g;
            forget += staged[1][t][r] * g;
        }
    } else if (p.narrow != 0) {
        for (uint r = 0; r < p.rank; r++) {
            const float g = m[p.g + r];
            gain += widened(n[p.gain + i * p.rank + r]) * g;
            forget += widened(n[p.forget + i * p.rank + r]) * g;
        }
    } else {
        for (uint r = 0; r < p.rank; r++) {
            const float g = m[p.g + r];
            gain += c[p.gain + i * p.rank + r] * g;
            forget += c[p.forget + i * p.rank + r] * g;
        }
    }
    const float cur = m[p.cur + i];
    m[p.dst + i] = (cur - tanhf(forget) * cur) + tanhf(gain) * m[p.message + i];
}

extern "C" __global__ void control(float *m, const float *c, const ushort *n, const float *,
                                   ControlParams p, uint step) {
    __shared__ ControlStage stage;
    POSITION(blockIdx.z)
    control_block(m, c, n, p, stage, blockIdx.x);
}

// The gates on a layer's three attention inputs, three runs of `control`,
// as one: the first's blocks, then the second's, then the third's, each
// block doing what it does in `control`. cuda.rs gives each part its own
// whole blocks, so that a block's rows are all of one part.

struct ControlsParams {
    ControlParams part[3];
};

extern "C" __global__ void controls(float *m, const float *c, const ushort *n, const float *,
                                    ControlsParams p, uint step) {
    __shared__ ControlStage stage;
    const uint per = (p.part[0].e + blockDim.x - 1) / blockDim.x;
    const uint which = blockIdx.x / per;
    if (which >= 3) {
        return;
    }
    POSITION(blockIdx.z)
    const ControlParams mine = which == 0 ? p.part[0] : which == 1 ? p.part[1] : p.part[2];
    control_block(m, c, n, mine, stage, blockIdx.x % per);
}

// ---------------------------------------------------------------------
// The causal convolution over the last four inputs of each channel, with
// its residual. One thread per channel and position.
//
// The three inputs before a position's own are those of the positions
// before it: batch-mates' where there are that many, and otherwise the
// channel's history (the first extra, three floats per channel, oldest
// first), which is what the batch found and is written here only for a
// batch of one position, whose history afterwards is what it read, moved
// on by its own input; a longer batch leaves that to `conv_keep`.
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
    uint history;   // in the first extra, counted in channels
    uint add;       // in m, or NONE
    float scale;
    uint batch;     // positions, for `conv_keep`
};

// Channel `ch` of position `b`, whose memory `m` is already.
static __device__ __forceinline__ void conv_channel(float *m, const float *c, float *history,
                                                    ConvParams p, uint step, uint ch, uint b) {
    float *cell = history + (p.history + ch) * 3;
    const float *mine = m + p.src + ch;
    const float cur = mine[0];
    // Lag 3, 2, 1: from the batch when it reaches back that far.
    const float x0 = b >= 3 ? *(mine - 3 * (ulong)step) : cell[b];
    const float x1 = b >= 2 ? *(mine - 2 * (ulong)step) : cell[b + 1];
    const float x2 = b >= 1 ? *(mine - (ulong)step) : cell[b + 2];
    const float4 x = make_float4(x0, x1, x2, cur);
    float sum = dot(x, x4(c + p.weight + ch * 4));
    if (p.taps != NONE) {
        const float4 t = x4(m + p.taps + (ch / p.per_head) * 4);
        sum += dot(make_float4(x.w, x.z, x.y, x.x), t);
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

extern "C" __global__ void conv(float *m, const float *c, float *history, const float *,
                                ConvParams p, uint step) {
    const uint ch = FLAT_X;
    if (ch >= p.channels) {
        return;
    }
    POSITION(blockIdx.z)
    conv_channel(m, c, history, p, step, ch, blockIdx.z);
}

// Two convolutions side by side, a layer's of k and of v, in one run: the
// first's channels, then the second's, each thread doing what `conv` does
// for its channel.

struct ConvPair {
    ConvParams part[2];
};

extern "C" __global__ void conv_pair(float *m, const float *c, float *history, const float *,
                                     ConvPair p, uint step) {
    uint ch = FLAT_X;
    const bool second = ch >= p.part[0].channels;
    const ConvParams mine = second ? p.part[1] : p.part[0];
    if (second) {
        ch -= p.part[0].channels;
    }
    if (ch >= mine.channels) {
        return;
    }
    POSITION(blockIdx.z)
    conv_channel(m, c, history, mine, step, ch, blockIdx.z);
}

// ---------------------------------------------------------------------
// `depth_mix` with the small steps next to it in the same run, for one
// position alone, whose steps then take a run each for very little work.
// Before the mix, where there is one query and so one block: the
// convolution whose output is the mix's last state, as `conv` does it
// (`conv.channels` 0 for none), and the norm of a block that starts there,
// one of the mix's states, as `norm_wide` does it (`block.src` NONE for
// none). After it: each query's output normalized as `norm_wide` does
// (`post[q].src` NONE for none). The block has the threads `depth_mix` and
// `norm_wide` have, so each sum is added up as there. What one step writes
// the next reads only after a barrier on the whole block.

struct MixPlusParams {
    MixParams mix;
    ConvParams conv;
    NormParams block;
    NormParams post[3];
};

// Channels a thread of `depth_mix_plus` reads for at once: one by one,
// each channel's reads would wait for the one before's writes.
#define CONV_SPREAD 4

extern "C" __global__ void depth_mix_plus(float *m, const float *c, float *history, const float *,
                                          MixPlusParams p, uint step) {
    __shared__ float part[8 * WIDE_GROUPS];
    const uint threads = blockDim.x;
    const uint q = blockIdx.x;
    if (q >= 3) {
        return;
    }
    const ConvParams conv = p.conv;
    for (uint ch0 = threadIdx.x; ch0 < conv.channels; ch0 += CONV_SPREAD * threads) {
        float4 x[CONV_SPREAD], w[CONV_SPREAD], t[CONV_SPREAD];
        float add[CONV_SPREAD];
        #pragma unroll
        for (uint k = 0; k < CONV_SPREAD; k++) {
            const uint ch = ch0 + k * threads;
            if (ch < conv.channels) {
                const float *cell = history + (conv.history + ch) * 3;
                x[k] = make_float4(cell[0], cell[1], cell[2], m[conv.src + ch]);
                w[k] = x4(c + conv.weight + ch * 4);
                if (conv.taps != NONE) {
                    t[k] = x4(m + conv.taps + (ch / conv.per_head) * 4);
                }
                if (conv.add != NONE) {
                    add[k] = m[conv.add + ch];
                }
            }
        }
        #pragma unroll
        for (uint k = 0; k < CONV_SPREAD; k++) {
            const uint ch = ch0 + k * threads;
            if (ch < conv.channels) {
                // What `conv_channel` does with these, for position 0 of
                // a batch of one.
                const float4 xk = x[k];
                float sum = dot(xk, w[k]);
                if (conv.taps != NONE) {
                    sum += dot(make_float4(xk.w, xk.z, xk.y, xk.x), t[k]);
                }
                float out = (xk.w + sum) * conv.scale;
                if (conv.add != NONE) {
                    out += add[k];
                }
                m[conv.dst + ch] = out;
                if (conv.batch == 1) {
                    float *cell = history + (conv.history + ch) * 3;
                    cell[0] = xk.y;
                    cell[1] = xk.z;
                    cell[2] = xk.w;
                }
            }
        }
    }
    if (p.block.src != NONE) {
        norm_long(m, c, p.block, part);
    }
    __syncthreads();
    mix_query(m, c, p.mix, part, q);
    const NormParams post = q == 0 ? p.post[0] : q == 1 ? p.post[1] : p.post[2];
    if (post.src != NONE) {
        __syncthreads();
        norm_long(m, c, post, part);
    }
}

// The history after the batch: the last three inputs of each channel.
// One thread per channel, run once for a batch of several, after `conv`.
extern "C" __global__ void conv_keep(float *m, const float *, float *history, const float *,
                                     ConvParams p, uint step) {
    const uint ch = FLAT_X;
    if (ch >= p.channels) {
        return;
    }
    float *cell = history + (p.history + ch) * 3;
    const float old[3] = {cell[0], cell[1], cell[2]};
    for (uint i = 0; i < 3; i++) {
        // The input 3 - i positions before the next one.
        const uint from = p.batch + i;
        cell[i] = from >= 3 ? m[(ulong)(from - 3) * step + p.src + ch] : old[from];
    }
}

// ---------------------------------------------------------------------
// A position's keys and values join the cache, as halves. One thread
// per value and position; `pos` is the batch's first. The extras are the
// slot's key and value caches, `kv` halves per position.

struct StoreParams {
    uint kv;
    uint k;
    uint v;
    uint pos;
    uint cap;       // positions the caches have room for
};

extern "C" __global__ void store_kv(float *m, const float *, __half *keys, __half *values,
                                    StoreParams p, uint step) {
    const uint i = FLAT_X;
    if (i >= p.kv) {
        return;
    }
    POSITION(blockIdx.z)
    const ulong pos = p.pos + blockIdx.z;
    keys[pos * p.kv + i] = __float2half(m[p.k + i]);
    values[(ulong)i * p.cap + pos] = __float2half(m[p.v + i]);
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
// (mm.cu) and are then left out here: `dot` says whether the scores are
// still to be computed, and `attend_gate` finishes the values.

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
static __device__ __forceinline__ uint oldest_of(uint pos, uint window) {
    return window != NONE && pos + 1 > window ? pos + 1 - window : 0;
}

// Four halves from `h`, as floats.
static __device__ __forceinline__ float4 halves4(const __half *h) {
    return make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]),
                       __half2float(h[3]));
}

// The same from the two words of `w`.
static __device__ __forceinline__ float4 halves4_of(uint2 w) {
    const float2 lo = half_pair(w.x), hi = half_pair(w.y);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// One thread per (cached position from `base`, head) and position. The
// keys of a block's positions are read into memory the block shares first,
// in whole lines and all at once (a thread reading its own key alone reads
// a line for every thread of the warp, one after another), when they are
// 128 halves on a 16-byte boundary and cuda.rs gives 64 threads a block.
#define KEY_HALVES 128
#define KEY_BLOCK 64

extern "C" __global__ void attend_scores(float *m, const float *c, const __half *keys,
                                         float *scratch, AttendParams p, uint step) {
    __shared__ uint staged[KEY_BLOCK][KEY_HALVES / 2 + 1];
    const uint z = blockIdx.z;
    const uint x = FLAT_X;
    const uint pos = p.pos + z;
    const uint p0 = p.base + x;
    const uint h = blockIdx.y;
    const uint oldest = oldest_of(pos, p.window);
    const __half *head_keys = keys + (h / p.share) * p.d;
    const bool staging = p.dot != 0 && p.d == KEY_HALVES && blockDim.x == KEY_BLOCK
        && h < p.heads && (((size_t)head_keys | ((size_t)p.kv * 2)) & 15) == 0;
    if (staging) {
        const uint first = p.base + blockIdx.x * KEY_BLOCK;
        const uint lo = max(first, oldest);
        const uint hi = min(first + KEY_BLOCK - 1, pos);
        if (lo <= hi) {
            const uint chunks = (hi - lo + 1) * (KEY_HALVES / 8);
            uint4 got[KEY_HALVES / 8];
            #pragma unroll
            for (uint k = 0; k < KEY_HALVES / 8; k++) {
                const uint at = threadIdx.x + k * KEY_BLOCK;
                if (at < chunks) {
                    got[k] = ((const uint4 *)(head_keys + (ulong)(lo + at / 16) * p.kv))[at % 16];
                }
            }
            #pragma unroll
            for (uint k = 0; k < KEY_HALVES / 8; k++) {
                const uint at = threadIdx.x + k * KEY_BLOCK;
                if (at < chunks) {
                    uint *to = &staged[lo - first + at / 16][4 * (at % 16)];
                    to[0] = got[k].x;
                    to[1] = got[k].y;
                    to[2] = got[k].z;
                    to[3] = got[k].w;
                }
            }
        }
        __syncthreads();
    }
    if (p0 < oldest || p0 > pos || h >= p.heads) {
        return;
    }
    m += (ulong)z * step;
    float *cell = scratch + ((ulong)z * p.heads + h) * p.span + x;
    float score = *cell;
    if (staging) {
        const float *q = m + p.q + h * p.d;
        const uint *mine = staged[threadIdx.x];
        score = 0.0f;
        for (uint i = 0; i < KEY_HALVES; i += 4) {
            score += dot(x4(q + i), halves4_of(make_uint2(mine[i / 2], mine[i / 2 + 1])));
        }
        score *= p.kq_scale;
    } else if (p.dot != 0) {
        const float *q = m + p.q + h * p.d;
        const __half *key = head_keys + (ulong)p0 * p.kv;
        score = 0.0f;
        for (uint i = 0; i < p.d; i += 4) {
            score += dot(x4(q + i), halves4(key + i));
        }
        score *= p.kq_scale;
    }
    const uint distance = pos - p0;
    if (distance < p.extent) {
        const float *b = c + p.bias + distance * p.n_rel;
        const float *r = m + p.r + h * p.n_rel;
        for (uint i = 0; i < p.n_rel; i++) {
            score += b[i] * r[i];
        }
    }
    *cell = score - m[p.sinks + h];
}

// One wide block per head and position: its scores become softmax
// weights.
// Head `h` of position `z`'s scores become weights, by the whole block.
static __device__ __forceinline__ void weights_row(float *scratch, AttendParams p, float *part,
                                                   uint h, uint z) {
    const uint tid = threadIdx.x;
    const uint lane = tid % LANES;
    const uint sg = tid / LANES;
    const uint groups = blockDim.x / LANES;
    const uint threads = blockDim.x;
    const uint pos = p.pos + z;
    const uint oldest = oldest_of(pos, p.window);
    const uint count = pos - oldest + 1;
    float *all = scratch + ((ulong)z * p.heads + h) * p.span;
    float *row = all + (oldest - p.base);
    float top = -INFINITY_F;
    for (uint i = tid; i < count; i += threads) {
        top = fmaxf(top, row[i]);
    }
    const float mine = warp_max(top);
    if (lane == 0) {
        part[sg] = mine;
    }
    __syncthreads();
    // The sink's score of zero is part of the maximum.
    top = 0.0f;
    for (uint g = 0; g < groups; g++) {
        top = fmaxf(top, part[g]);
    }
    __syncthreads();
    float sum = 0.0f;
    for (uint i = tid; i < count; i += threads) {
        sum += expf(row[i] - top);
    }
    const float added = warp_sum(sum);
    if (lane == 0) {
        part[sg] = added;
    }
    __syncthreads();
    float total = expf(-top);
    for (uint g = 0; g < groups; g++) {
        total += part[g];
    }
    const float inv = 1.0f / total;
    for (uint i = tid; i < count; i += threads) {
        row[i] = expf(row[i] - top) * inv;
    }
    // What this position does not see weighs nothing.
    for (uint i = tid; i < p.span; i += threads) {
        if (i < oldest - p.base || i > pos - p.base) {
            all[i] = 0.0f;
        }
    }
}

extern "C" __global__ void attend_weights(float *, const float *, float *scratch, const float *,
                                          AttendParams p, uint) {
    __shared__ float part[WIDE_GROUPS];
    weights_row(scratch, p, part, blockIdx.x, blockIdx.z);
}

// Both, in one run: one wide block per head and position finds the scores
// of its row, a thread a cell as `attend_scores` finds each (the same sums
// in the same order, whichever way the key is read), and once they are
// all written makes them weights as `attend_weights` does with as many
// threads.
extern "C" __global__ void attend_softmax(float *m, const float *c, const __half *keys,
                                          float *scratch, AttendParams p, uint step) {
    __shared__ float part[WIDE_GROUPS];
    const uint z = blockIdx.z;
    const uint h = blockIdx.x;
    const uint pos = p.pos + z;
    const uint oldest = oldest_of(pos, p.window);
    m += (ulong)z * step;
    const __half *head_keys = keys + (h / p.share) * p.d;
    // Four halves in one read where every key's start is on a boundary of
    // eight bytes.
    const bool wide = ((((size_t)head_keys | ((size_t)p.kv * 2)) & 7) == 0) && p.d % 4 == 0;
    for (uint x = threadIdx.x; x < p.span; x += blockDim.x) {
        const uint p0 = p.base + x;
        if (p0 < oldest || p0 > pos || h >= p.heads) {
            continue;
        }
        float *cell = scratch + ((ulong)z * p.heads + h) * p.span + x;
        float score = *cell;
        if (p.dot != 0) {
            const float *q = m + p.q + h * p.d;
            const __half *key = head_keys + (ulong)p0 * p.kv;
            score = 0.0f;
            if (wide) {
                const uint2 *key8 = (const uint2 *)key;
                for (uint i = 0; i < p.d; i += 4) {
                    score += dot(x4(q + i), halves4_of(key8[i / 4]));
                }
            } else {
                for (uint i = 0; i < p.d; i += 4) {
                    score += dot(x4(q + i), halves4(key + i));
                }
            }
            score *= p.kq_scale;
        }
        const uint distance = pos - p0;
        if (distance < p.extent) {
            const float *b = c + p.bias + distance * p.n_rel;
            const float *r = m + p.r + h * p.n_rel;
            for (uint i = 0; i < p.n_rel; i++) {
                score += b[i] * r[i];
            }
        }
        *cell = score - m[p.sinks + h];
    }
    __syncthreads();
    weights_row(scratch, p, part, h, z);
}

// One block of a warp per VALUE_ROWS (value index, head) pairs and
// position, as cuda.rs launches it: lane l adds up the cached positions l,
// l + 32, ..., so that a long view is thirty-two short sums and not one
// long one. A warp's rows share the weights it reads, and their reads are
// issued together.
#define VALUE_ROWS 4

extern "C" __global__ void attend_values(float *m, const float *, const __half *values,
                                         const float *scratch, AttendParams p, uint step) {
    const uint lane = threadIdx.x;
    const uint per_warp = (p.d * p.heads) / gridDim.x;
    POSITION(blockIdx.z)
    const uint pos = p.pos + blockIdx.z;
    const uint oldest = oldest_of(pos, p.window);
    const uint count = pos - oldest + 1;
    if (per_warp == VALUE_ROWS && p.d % VALUE_ROWS == 0) {
        // The rows are value indices i0 .. i0 + 3 of one head.
        const uint first = blockIdx.x * VALUE_ROWS;
        const uint h = first / p.d;
        const uint i0 = first % p.d;
        const float *weight = scratch + ((ulong)blockIdx.z * p.heads + h) * p.span + (oldest - p.base);
        const __half *value = values + (ulong)((h / p.share) * p.d + i0) * p.cap + oldest;
        float sum[VALUE_ROWS];
        #pragma unroll
        for (uint r = 0; r < VALUE_ROWS; r++) {
            sum[r] = 0.0f;
        }
        uint at = lane;
        for (; at + LANES < count; at += 2 * LANES) {
            const float w0 = weight[at], w1 = weight[at + LANES];
            __half v0[VALUE_ROWS], v1[VALUE_ROWS];
            #pragma unroll
            for (uint r = 0; r < VALUE_ROWS; r++) {
                v0[r] = value[(ulong)r * p.cap + at];
                v1[r] = value[(ulong)r * p.cap + at + LANES];
            }
            #pragma unroll
            for (uint r = 0; r < VALUE_ROWS; r++) {
                sum[r] += w0 * __half2float(v0[r]);
                sum[r] += w1 * __half2float(v1[r]);
            }
        }
        for (; at < count; at += LANES) {
            const float w0 = weight[at];
            #pragma unroll
            for (uint r = 0; r < VALUE_ROWS; r++) {
                sum[r] += w0 * __half2float(value[(ulong)r * p.cap + at]);
            }
        }
        #pragma unroll
        for (uint r = 0; r < VALUE_ROWS; r++) {
            const float total = warp_sum(sum[r]);
            if (lane == 0) {
                const float gate = m[p.gate + h * p.d + i0 + r];
                m[p.dst + h * p.d + i0 + r] = total * (1.0f / (1.0f + expf(-gate)));
            }
        }
        return;
    }
    for (uint row = blockIdx.x * per_warp; row < (blockIdx.x + 1) * per_warp; row++) {
        const uint h = row / p.d;
        const uint i = row % p.d;
        const float *weight = scratch + ((ulong)blockIdx.z * p.heads + h) * p.span + (oldest - p.base);
        const __half *value = values + (ulong)((h / p.share) * p.d + i) * p.cap + oldest;
        float sum = 0.0f;
        for (uint at = lane; at < count; at += LANES) {
            sum += weight[at] * __half2float(value[at]);
        }
        const float total = warp_sum(sum);
        if (lane == 0) {
            const float gate = m[p.gate + h * p.d + i];
            m[p.dst + h * p.d + i] = total * (1.0f / (1.0f + expf(-gate)));
        }
    }
}

// The averaged values, when the kernel for batches made them, times
// sigmoid(gate). One thread per value and position.
extern "C" __global__ void attend_gate(float *m, const float *, const float *, const float *,
                                       AttendParams p, uint step) {
    const uint i = FLAT_X;
    if (i >= p.heads * p.d) {
        return;
    }
    POSITION(blockIdx.z)
    m[p.dst + i] *= 1.0f / (1.0f + expf(-m[p.gate + i]));
}

// ---------------------------------------------------------------------
// The output head's soft cap, in place: cap * tanh(x / cap). One thread
// per value of the first extra.

struct CapParams {
    uint n;
    float cap;
};

extern "C" __global__ void softcap(float *, const float *, float *values, const float *,
                                   CapParams p, uint) {
    const uint at = FLAT_X;
    if (at < p.n) {
        values[at] = tanhf(values[at] * (1.0f / p.cap)) * p.cap;
    }
}

// ---------------------------------------------------------------------
// Routing. One block, a thread per expert: each finds its own place in
// the order. From the router's `n` logits in m: the `k` experts with the
// highest sigmoid + bias (ties to the lower index), written as uints, and
// their weights: the sigmoids, normalized to sum to `scale`.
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

extern "C" __global__ void topk(float *m, const float *c, const float *, const float *,
                                TopkParams p, uint step) {
    __shared__ float chosen[8];
    __shared__ float ranks[MAX_EXPERTS];
    POSITION(blockIdx.z)
    const uint e = threadIdx.x;
    const bool real = e < p.n;
    const float prob = real ? 1.0f / (1.0f + expf(-m[p.logits + e])) : 0.0f;
    const float rank = p.bias != NONE && real ? prob + c[p.bias + e] : prob;
    if (real) {
        ranks[e] = rank;
    }
    __syncthreads();
    // How many experts come before this one.
    uint place = 0;
    for (uint j = 0; j < p.n; j++) {
        const float other = ranks[j];
        place += (uint)(other > rank || (other == rank && j < e));
    }
    const bool taken = real && place < p.k;
    if (taken) {
        chosen[place] = prob;
    }
    __syncthreads();
    if (taken) {
        float sum = 0.0f;
        for (uint j = 0; j < p.k; j++) {
            sum += chosen[j];
        }
        sum += 1e-20f;
        ((uint *)(m + p.ids))[place] = e;
        m[p.weights + place] = prob / sum * p.scale;
    }
    if (p.rows != NONE) {
        uint *u = (uint *)m;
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
// common.cuh). One block for the whole batch, a thread per expert. From
// each position's `used` chosen experts, uints in its memory at `ids`, it
// writes two job tables in the first position's memory: one for the
// kernel that works a tile at a time, which pays off for an expert many
// positions chose, and one for the matvec kernels, for the rest. An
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

extern "C" __global__ void bucket(float *m, const float *, const float *, const float *,
                                  BucketParams p, uint step) {
    __shared__ uint counts[MAX_EXPERTS];
    const uint e = threadIdx.x;
    uint *u = (uint *)m;
    uint mine = 0;
    if (e < p.n) {
        for (uint b = 0; b < p.batch; b++) {
            const uint *ids = u + (ulong)b * step + p.ids;
            for (uint s = 0; s < p.used; s++) {
                mine += (uint)(ids[s] == e);
            }
        }
    }
    if (e < MAX_EXPERTS) {
        counts[e] = mine;
    }
    __syncthreads();
    // In each table: the jobs and the pairs of the experts before this
    // one, and all its jobs.
    uint rank[2] = {0, 0}, start[2] = {0, 0}, total[2] = {0, 0};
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
        uint *table = u + (tiled ? p.tiles.at : p.rows.at);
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
            const uint *ids = u + (ulong)b * step + p.ids;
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

extern "C" __global__ void situ_at(float *m, const float *, const float *, const float *,
                                   SituParams p, uint step) {
    const uint at = FLAT_X;
    if (at >= p.experts * p.n_ff) {
        return;
    }
    POSITION(blockIdx.z)
    const uint expert = at / p.n_ff;
    const uint i = at % p.n_ff;
    const float gate = m[p.src + expert * 2 * p.n_ff + i];
    const float up = m[p.src + expert * 2 * p.n_ff + p.n_ff + i];
    const float act = tanhf(gate * (1.0f / p.beta)) * p.beta * (1.0f / (1.0f + expf(-gate)));
    m[p.dst + at] = act * (tanhf(up * (1.0f / p.linear)) * p.linear);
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

extern "C" __global__ void weighted_sum_at(float *m, const float *, const float *, const float *,
                                           SumParams p, uint step) {
    const uint at = FLAT_X;
    if (at >= p.width) {
        return;
    }
    POSITION(blockIdx.z)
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

extern "C" __global__ void weighted_sum_conv(float *m, const float *c, float *history,
                                             const float *, SumConvParams p, uint step) {
    const uint at = FLAT_X;
    if (at >= p.sum.width) {
        return;
    }
    float sum = 0.0f;
    for (uint e = 0; e < p.sum.experts; e++) {
        sum += m[p.sum.src + e * p.sum.width + at] * m[p.sum.weights + e];
    }
    m[p.sum.dst + at] = sum;
    conv_channel(m, c, history, p.conv, step, at, 0);
}
