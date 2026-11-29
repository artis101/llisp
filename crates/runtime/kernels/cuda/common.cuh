// Shared by every CUDA kernel: compiled in front of each kernel's source,
// so there is one definition of the calling convention. It is the same
// convention as the Metal kernels' (kernels/gpu/common.metal), in CUDA's
// terms, and the two sets of kernels are meant to be read side by side.
//
// A matvec kernel computes y[row] = scale * dot(W[row], x) for a matrix
// stored in one weight format, rows of whole blocks one after another. It
// runs as blocks of one warp (32 threads), one block per row: the threads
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
// here: `rows * jobs` blocks, block b being row b % rows of job b / rows.
#define MATVEC_JOB \
    const uint lane = threadIdx.x; \
    const uint row = blockIdx.x % p.rows; \
    uint expert = 0, turns = p.batch, entries = 0; \
    if (p.jobs != NONE) { \
        const uint *table = ids + p.jobs; \
        const uint job = blockIdx.x / p.rows; \
        if (job >= table[0]) { \
            return; \
        } \
        expert = table[1 + 3 * job]; \
        turns = table[2 + 3 * job]; \
        entries = table[3 + 3 * job]; \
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

// An IEEE half from its sixteen bits.
static __device__ __forceinline__ float half_bits(uint bits) {
    return __half2float(__ushort_as_half((ushort)bits));
}

// An IEEE half stored at any byte offset, low byte first.
static __device__ __forceinline__ float half_at(const uchar *p) {
    return half_bits((uint)p[0] | ((uint)p[1] << 8));
}

// A little-endian 16-bit word at an even byte offset.
static __device__ __forceinline__ uint u16_at(const uchar *p) {
    return *(const ushort *)p;
}

// An IEEE half at an even byte offset.
static __device__ __forceinline__ float half_even(const uchar *p) {
    return half_bits(*(const ushort *)p);
}
