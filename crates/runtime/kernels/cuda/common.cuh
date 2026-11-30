// Shared by every CUDA kernel: compiled in front of each kernel's source,
// so there is one definition of the calling convention. It is the same
// convention as the Metal kernels' (kernels/gpu/common.metal), in CUDA's
// terms, and the two sets of kernels are meant to be read side by side.
//
// A matvec kernel computes y[row] = scale * dot(W[row], x) for a matrix
// stored in one weight format, rows of whole blocks one after another. It
// runs one warp (32 threads) per row, WARPS of them to a block: the threads
// share the row's weight blocks between them, and the row's sum is the sum
// over the warp.
//
// Every matvec kernel, and the kernel for batches, takes
//
//   w       the weights, at the first byte of row 0
//   x       the first input
//   y       the first output
//   p       MatvecParams
//   ids     as uints: the job table and the lists (see below)
//   scales  one float per expert, multiplied into the product
//
// A kernel that reads the weights in words wider than a byte says so in
// its entry of the MATVEC table in cuda.rs, and the host refuses weights
// that do not start on a multiple of that width.

#include <cuda_fp16.h>

typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned long long ulong;

#define NONE 0xffffffffu
#define LANES 32
// Warps to a block of a matvec kernel, a row each. A device runs only so
// many blocks at once, far fewer than it can run warps, and a row is
// mostly waiting for memory: one warp to a block left two thirds of the
// device idle.
#define WARPS 4
// A kernel may say how many of its blocks a multiprocessor should hold at
// once, with __launch_bounds__(WARPS * LANES, n): that bounds the registers
// the compiler gives a thread, and so how far ahead it can read, and how
// many warps hide each other's waits. Each n is the one measured fastest
// on the Orin; it changes only the speed.

struct MatvecParams {
    uint rows;
    uint cols;
    float scale;
    uint x_stride;      // floats from one slot's input to the next
    uint expert_bytes;  // bytes of one expert's matrix; 0 for a plain one
    uint jobs;          // where the job table starts in `ids`, or NONE
    uint batch;         // inputs, when there is no job table
    uint used;          // slots per position
    uint x_step;        // floats from one position's input to the next
    uint y_step;        // floats from one position's output to the next
    uint row_bytes;     // bytes of one row of weights
};

#define MATVEC_ARGS \
    const uchar *w, const float *x, float *y, MatvecParams p, const uint *ids, const float *scales

// One launch holds the same product for a whole batch of positions, and a
// row's block computes it for one position after another, each position's
// sum added up exactly as it would be alone. What the job table is, and
// what a slot is, is said in kernels/gpu/common.metal; it is the same
// here: `rows * jobs` warps, warp u being row u % rows of job u / rows.
#define MATVEC_JOB \
    const uint lane = threadIdx.x % LANES; \
    const uint unit = blockIdx.x * WARPS + threadIdx.x / LANES; \
    const uint row = unit % p.rows; \
    const uint job = unit / p.rows; \
    uint expert = 0, turns = p.batch, entries = 0; \
    if (p.jobs != NONE) { \
        const uint *table = ids + p.jobs; \
        if (job >= table[0]) { \
            return; \
        } \
        expert = table[1 + 3 * job]; \
        /* Never more than there are pairs, whatever the table says. */ \
        turns = min(table[2 + 3 * job], p.batch * p.used); \
        entries = table[3 + 3 * job]; \
    } else if (job != 0) { \
        return; \
    } \
    w += (ulong)expert * p.expert_bytes; \
    const float row_scale = p.scale * scales[expert]; \
    const float *const x_first = x; \
    float *const y_first = y;

// What follows, up to MATVEC_END, runs once for each of the job's
// (position, slot) pairs, with `x` and `y` that pair's input and output.
#define MATVEC_EACH \
    for (uint turn = 0; turn < turns; turn++) { \
        const uint entry = p.jobs != NONE ? ids[entries + turn] : turn; \
        const float *x = x_first + (ulong)(entry / p.used) * p.x_step + (entry % p.used) * p.x_stride; \
        float *y = y_first + (ulong)(entry / p.used) * p.y_step + (entry % p.used) * p.rows;

#define MATVEC_END }

// A matvec kernel reads its inputs with X4 and X8, four and eight floats
// from a multiple of four after `x`. Its source is compiled twice, after
// `#define X_ALIGNED 1` and after `#define X_ALIGNED 0`, and the host runs
// the first where every input starts on a boundary of four floats, as the
// graph puts them. There a read is one wide read with no test: testing
// the boundary at every read cost a row as much as a tenth of its time,
// in the test and in the narrow reads it guards.
#define X4(at) (X_ALIGNED ? *(const float4 *)(at) : x4(at))
#define X8(at, lo, hi) ((lo) = X4(at), (hi) = X4((at) + 4))

// The same for kernels that take R rows to a warp, so that the inputs a
// lane reads are read once for all R: `ceil(rows / R) * jobs` warps, warp
// u being rows R (u % groups) on of job u / groups. A lane's sums are added
// up in the order the one-row kernel adds them, so the bits are the same.
// Each kernel's R is its <FORMAT>_ROWS macro, which cuda.rs defines from
// the kernel's entry in its MATVEC table, the entry that sizes the grid; a
// format may be built with more than one R, for matrices of different
// sizes.
#define MATVEC_JOB_ROWS(R) \
    const uint lane = threadIdx.x % LANES; \
    const uint unit = blockIdx.x * WARPS + threadIdx.x / LANES; \
    const uint groups = (p.rows + (R) - 1) / (R); \
    const uint row0 = (unit % groups) * (R); \
    const uint job = unit / groups; \
    uint expert = 0, turns = p.batch, entries = 0; \
    if (p.jobs != NONE) { \
        const uint *table = ids + p.jobs; \
        if (job >= table[0]) { \
            return; \
        } \
        expert = table[1 + 3 * job]; \
        turns = min(table[2 + 3 * job], p.batch * p.used); \
        entries = table[3 + 3 * job]; \
    } else if (job != 0) { \
        return; \
    } \
    w += (ulong)expert * p.expert_bytes; \
    const float row_scale = p.scale * scales[expert]; \
    const float *const x_first = x; \
    float *const y_first = y;

// The first byte of row row0 + i of a job: past the last row, the last
// row again, whose sums nobody writes.
#define ROW_AT(i, row_bytes) (w + (ulong)min(row0 + (i), p.rows - 1) * (row_bytes))

// The sum of a value over the warp, the same in every lane.
static __device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

static __device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// Writes a row's sum: the lanes' partial sums, added, times the scale.
static __device__ __forceinline__ void write_row(float *y, float scale, uint row, float sum, uint lane) {
    const float total = warp_sum(sum);
    if (lane == 0) {
        y[row] = total * scale;
    }
}

// Writes R rows' sums, row0 + i for sum[i], those that are rows.
template <int R>
static __device__ __forceinline__ void write_rows(float *y, float scale, uint row0, uint rows,
                                                  const float *sum, uint lane) {
    #pragma unroll
    for (int i = 0; i < R; i++) {
        const float total = warp_sum(sum[i]);
        if (lane == 0 && row0 + i < rows) {
            y[row0 + i] = total * scale;
        }
    }
}

// The sum of a value over each half of the warp, lanes 0 to 15 and lanes
// 16 to 31 apart, the same in every lane of the half.
static __device__ __forceinline__ float half_warp_sum(float value) {
    for (int offset = 8; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// Writes the sums of a warp whose halves take H rows each: lanes 0 to 15
// rows row0 to row0 + H - 1, lanes 16 to 31 the H after them; sum[i] is
// the lane's part of its half's row i. Those that are rows.
template <int H>
static __device__ __forceinline__ void write_half_rows(float *y, float scale, uint row0, uint rows,
                                                       const float *sum, uint lane) {
    const uint first = row0 + (lane / 16) * H;
    #pragma unroll
    for (int i = 0; i < H; i++) {
        const float total = half_warp_sum(sum[i]);
        if (lane % 16 == 0 && first + i < rows) {
            y[first + i] = total * scale;
        }
    }
}

// An IEEE half from its sixteen bits.
static __device__ __forceinline__ float half_bits(uint bits) {
    return __half2float(__ushort_as_half((ushort)bits));
}

// An IEEE half stored at any byte offset, low byte first.
static __device__ __forceinline__ float half_at(const uchar *p) {
    return half_bits((uint)p[0] | ((uint)p[1] << 8));
}

// The float whose top half is the 16 bits of a BF16 value.
static __device__ __forceinline__ float widened(ushort bits) {
    return __uint_as_float((uint)bits << 16);
}

// Four of them from any even byte offset: in one read where they lie on
// a boundary of eight bytes.
static __device__ __forceinline__ float4 widened4(const ushort *v) {
    uint lo, hi;
    if (((size_t)v & 7) == 0) {
        const uint2 both = *(const uint2 *)v;
        lo = both.x;
        hi = both.y;
    } else {
        lo = (uint)v[0] | ((uint)v[1] << 16);
        hi = (uint)v[2] | ((uint)v[3] << 16);
    }
    return make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u),
                       __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u));
}

// A little-endian 16-bit word at an even byte offset.
static __device__ __forceinline__ uint u16_at(const uchar *p) {
    return *(const ushort *)p;
}

// An IEEE half at an even byte offset.
static __device__ __forceinline__ float half_even(const uchar *p) {
    return half_bits(*(const ushort *)p);
}

// Four floats, as Metal's float4 holds them: CUDA's float4 with the few
// operations the format kernels use, so that they read as the Metal ones.
static __device__ __forceinline__ float4 operator+(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

static __device__ __forceinline__ float4 operator+(float4 a, float b) {
    return make_float4(a.x + b, a.y + b, a.z + b, a.w + b);
}

static __device__ __forceinline__ float4 operator-(float4 a, float b) {
    return make_float4(a.x - b, a.y - b, a.z - b, a.w - b);
}

static __device__ __forceinline__ float4 operator*(float4 a, float b) {
    return make_float4(a.x * b, a.y * b, a.z * b, a.w * b);
}

static __device__ __forceinline__ float4 operator*(float a, float4 b) {
    return b * a;
}

static __device__ __forceinline__ float dot(float4 a, float4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

// The four values from `x`, at any float boundary: in one read where
// they lie on a boundary of four floats, which is where the graph puts
// its inputs, and a read is what a row's time goes on.
static __device__ __forceinline__ float4 x4(const float *x) {
    if (((size_t)x & 15) == 0) {
        return *(const float4 *)x;
    }
    return make_float4(x[0], x[1], x[2], x[3]);
}

// Eight inputs from any float boundary.
static __device__ __forceinline__ void x8(const float *x, float4 &lo, float4 &hi) {
    lo = x4(x);
    hi = x4(x + 4);
}

// Writes four values to out[0..4].
static __device__ __forceinline__ void put4(float *out, float4 v) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

// The four bytes of `word`, low byte first, as unsigned values.
static __device__ __forceinline__ float4 ubytes4(uint word) {
    return make_float4((float)(word & 255u), (float)((word >> 8) & 255u),
                       (float)((word >> 16) & 255u), (float)(word >> 24));
}

// Byte J of `word`, sign-extended to 32 bits: one byte permute.
template <int J>
static __device__ __forceinline__ int sbyte(uint word) {
    uint out;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(out) : "r"(word), "n"((((8 + J) * 0x111) << 4) | J));
    return (int)out;
}

// The four bytes of `word`, low byte first, as signed values. A byte
// converted as a signed char takes the device's slow conversion unit; as
// a sign-extended int it takes the fast one, and the value is the same.
static __device__ __forceinline__ float4 sbytes4(uint word) {
    return make_float4((float)sbyte<0>(word), (float)sbyte<1>(word),
                       (float)sbyte<2>(word), (float)sbyte<3>(word));
}

// 0x01 in byte j for each bit j set of the low four of `bits`.
static __device__ __forceinline__ uint byte_ones(uint bits) {
    return ((bits & 15u) * 0x00204081u) & 0x01010101u;
}

// Four magnitudes, bytes from 1 to 127, as floats, byte j negated where
// bit j of `bits` is set: -m is (m ^ 0xff) + 1 in a byte, and no byte
// carries into the next.
static __device__ __forceinline__ float4 signed4(uint magnitudes, uint bits) {
    const uint ones = byte_ones(bits);
    return sbytes4((magnitudes ^ (ones * 255u)) + ones);
}

// 0x80 in byte j for each bit j set of the low four of `bits`: four
// shifted copies of the bits, none overlapping another, each with its bit
// j at the top of byte j.
static __device__ __forceinline__ uint sign_bytes(uint bits) {
    return ((bits & 15u) * 0x10204080u) & 0x80808080u;
}

// Four magnitudes, bytes, as floats times 2^-24, byte j negated where byte
// j of `signs` is 0x80. A magnitude byte with a sign byte above it is an
// IEEE half with no exponent bits, a subnormal, which is its low ten bits
// times 2^-24 exactly, of either sign: two byte permutes make the four,
// and a half becomes a float in one step, where a byte takes a negation
// and a conversion each. The 2^24 is put back once per row; a power of
// two moves every product and sum by the same amount, so the bits are
// those of the unscaled sums (short of products below 2^-126, which would
// take inputs below 2^-105).
static __device__ __forceinline__ float4 tiny4(uint magnitudes, uint signs) {
    const uint lo = __byte_perm(magnitudes, signs, 0x5140);
    const uint hi = __byte_perm(magnitudes, signs, 0x7362);
    return make_float4(half_bits(lo & 0xffffu), half_bits(lo >> 16),
                       half_bits(hi & 0xffffu), half_bits(hi >> 16));
}

#define TINY_UNSCALE 16777216.0f

// The full eight sign bits of an IQ2 sign index: the seven stored ones and
// their parity on top (ggml's ksigns_iq2xs, without the table).
static __device__ __forceinline__ uint iq2_signs(uint index) {
    return index | (((uint)__popc(index) & 1u) << 7);
}

// The two IEEE halves of a 32-bit word, the low one first.
static __device__ __forceinline__ float2 half_pair(uint word) {
    return make_float2(half_bits(word & 0xffffu), half_bits(word >> 16));
}
