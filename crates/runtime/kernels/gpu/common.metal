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
