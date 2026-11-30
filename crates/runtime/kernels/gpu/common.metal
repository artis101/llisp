// Shared by every kernel. Prepended to each kernel's source before it is
// compiled, so there is one definition of the calling convention.
//
// A matvec kernel computes y[row] = scale * dot(W[row], x) for a matrix
// stored in one weight format, rows of whole blocks one after another.
//
//   buffer 0  the weights, bound at the first byte of row 0
//   buffer 1  x, `cols` floats
//   buffer 2  y, `rows` floats
//   buffer 3  MatvecParams
//
// It is dispatched as threadgroups of one SIMD group (32 threads) each,
// one per row, or per span of rows for a kernel built on MATVEC_JOB_SPAN.
// The threads of a group share the row's blocks between them, lane
// `i` taking blocks i, i + 32, ..., and the row's sum is their `simd_sum`.
//
// A kernel that reads the weights in words wider than a byte says so in
// its entry of the MATVEC table in gpu.rs, and the host refuses weights
// that do not start on a multiple of that width.

#include <metal_stdlib>
using namespace metal;

#define NONE 0xffffffffu

struct MatvecParams {
    uint rows;
    uint cols;
    float scale;
    uint x_stride;      // floats from one slot's input to the next
    uint expert_bytes;  // bytes of one expert's matrix; 0 for a plain one
    uint jobs;          // where the job table starts in `ids`, or NONE
    uint batch;         // positions, when there is no job table
    uint used;          // slots per position
    uint x_step;        // floats from one position's input to the next
    uint y_step;        // floats from one position's output to the next
    uint row_bytes;     // bytes of one row of weights
};

// One dispatch holds the same product for a whole batch of positions, and
// a row's threadgroup computes it for one position after another: the
// row's weights are fetched from memory once however many positions use
// them, and each position's sum is added up exactly as it would be alone.
//
// A plain matrix is one job, `rows` threadgroups: every position's input,
// `x_step` floats apart, gives that position's output, `y_step` apart.
//
// With experts, each position has `used` slots, a slot being one expert
// it chose: slot s of a position reads its input `x_stride` floats after
// slot s - 1's and writes its `rows` outputs after slot s - 1's. The work
// is grouped by expert, a job per expert in use, so that an expert many
// positions chose is still read once: it is `rows * jobs` threadgroups,
// group g being row g % rows of job g / rows. The job table is how many
// jobs there are, then three uints per job: which expert, how many
// (position, slot) pairs of it the job has, and where its list of them
// starts in `ids`; an entry of the list is position * used + slot. The
// dispatch is sized for the most jobs there could be, and a group past
// the last job does nothing.
//
//   buffer 4  ids, as uints: the job table and the lists
//   buffer 5  scales, one float per expert, multiplied into the product
#define MATVEC_JOB MATVEC_JOB_IN(group.x % p.rows, group.x / p.rows)

// The same for a kernel whose SIMD groups take `span` rows each: group g
// takes the g % spans'th span of a job's rows, `span` of them (the last
// span maybe fewer), of job g / spans. `row` is the span's first row and
// `span_rows` how many it has. The kernel's entry in the MATVEC table
// gives the span, and the dispatch is sized from it.
#define MATVEC_JOB_SPAN(span) \
    const uint spans_ = (p.rows + (span) - 1) / (span); \
    if (p.jobs == NONE && group.x >= spans_) { \
        return; \
    } \
    MATVEC_JOB_IN(group.x % spans_ * (span), group.x / spans_) \
    const uint span_rows = min(uint(span), p.rows - row);

#define MATVEC_JOB_IN(first, job_of) \
    const uint row = (first); \
    uint expert = 0, turns = p.batch, entries = 0; \
    if (p.jobs != NONE) { \
        device const uint *table = ids + p.jobs; \
        const uint job = (job_of); \
        if (job >= table[0]) { \
            return; \
        } \
        expert = table[1 + 3 * job]; \
        /* Never more than there are pairs, whatever the table says. */ \
        turns = min(table[2 + 3 * job], p.batch * p.used); \
        entries = table[3 + 3 * job]; \
    } \
    w += ulong(expert) * p.expert_bytes; \
    const float row_scale = p.scale * scales[expert]; \
    device const float *const x_first = x; \
    device float *const y_first = y;

// What follows, up to MATVEC_END, runs once for each of the job's
// (position, slot) pairs, with `x` and `y` that pair's input and output.
#define MATVEC_EACH \
    for (uint turn = 0; turn < turns; turn++) { \
        const uint entry = p.jobs != NONE ? ids[entries + turn] : turn; \
        device const float *x = x_first + ulong(entry / p.used) * p.x_step + (entry % p.used) * p.x_stride; \
        device float *y = y_first + ulong(entry / p.used) * p.y_step + (entry % p.used) * p.rows;

#define MATVEC_END }

#define LANES 32

// An IEEE half stored at any byte offset, low byte first.
static inline float half_at(device const uchar *p) {
    return float(as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8))));
}

// A little-endian 16-bit word at an even byte offset.
static inline uint u16_at(device const uchar *p) {
    return *(device const ushort *)p;
}

// An IEEE half at an even byte offset.
static inline float half_even(device const uchar *p) {
    return float(as_type<half>(*(device const ushort *)p));
}

// Eight inputs from any float boundary.
static inline void x8(device const float *x, thread float4 &lo, thread float4 &hi) {
    lo = float4(*(device const packed_float4 *)x);
    hi = float4(*(device const packed_float4 *)(x + 4));
}

// Writes a row's sum: the lanes' partial sums, added, times the scale.
static inline void write_row(device float *y, float scale, uint row, float sum, ushort lane) {
    const float total = simd_sum(sum);
    if (lane == 0) {
        y[row] = total * scale;
    }
}

// 0x01 in byte j for each bit j set of the low four of `bits`.
static inline uint byte_ones(uint bits) {
    return ((bits & 15u) * 0x00204081u) & 0x01010101u;
}

// Four magnitudes, bytes from 1 to 127, as floats, byte j negated where
// bit j of `bits` is set: -m is (m ^ 0xff) + 1 in a byte, and no byte
// carries into the next.
static inline float4 signed4(uint magnitudes, uint bits) {
    const uint ones = byte_ones(bits);
    return float4(as_type<char4>((magnitudes ^ (ones * 255u)) + ones));
}

// Four halves, two to a word, low first, as floats: exact. The codebook
// grids are kept as halves (see half_tables in gpu.rs) because this costs
// next to nothing on the device, where taking bytes out of a word and
// converting them costs several instructions a weight.
static inline float4 halves4(uint2 words) {
    return float4(as_type<half4>(words));
}

// `x` with element j negated where bit j of `bits` is set. A select: the
// same thing as an exclusive-or on the sign bits made the IQ2 kernels 5
// to 8% slower on an M4.
static inline float4 flip4(float4 x, uint bits) {
    return select(x, -x, (uint4(bits) & uint4(1, 2, 4, 8)) != 0u);
}

// The full eight sign bits of an IQ2 sign index: the seven stored ones and
// their parity on top (ggml's ksigns_iq2xs, without the table).
static inline uint iq2_signs(uint index) {
    return index | ((popcount(index) & 1u) << 7);
}
