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
// It is dispatched as `rows` threadgroups of one SIMD group (32 threads)
// each. The threads of a group share the row's blocks between them, lane
// `i` taking blocks i, i + 32, ..., and the row's sum is their `simd_sum`.
//
// A kernel that reads the weights in words wider than a byte says so in
// its entry of the MATVEC table in gpu.rs, and the host refuses weights
// that do not start on a multiple of that width.

#include <metal_stdlib>
using namespace metal;

struct MatvecParams {
    uint rows;
    uint cols;
    float scale;
};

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
static inline void write_row(device float *y, constant MatvecParams &p, uint row, float sum, ushort lane) {
    const float total = simd_sum(sum);
    if (lane == 0) {
        y[row] = total * p.scale;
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

// The full eight sign bits of an IQ2 sign index: the seven stored ones and
// their parity on top (ggml's ksigns_iq2xs, without the table).
static inline uint iq2_signs(uint index) {
    return index | ((popcount(index) & 1u) << 7);
}
