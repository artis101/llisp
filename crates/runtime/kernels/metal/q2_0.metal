// Q2_0 weights times a vector: output[r] = sum over c of W[r][c] * input[c].
//
// One thread computes one output row. A row is cols / 64 blocks, back to
// back; a block is 18 bytes, laid out as ggml's block_q2_0:
//
//   bytes 0-1    d, an IEEE half, little-endian
//   bytes 2-17   64 two-bit codes, four per byte, lowest bits first: value j
//                is bits 2*(j % 4) and up of byte j / 4
//
// and a weight is (code - 1) * d, so the four codes mean -d, 0, +d and +2d.
// Blocks are 18 bytes, so d is not aligned and is assembled from its two
// bytes rather than read through a half*.
//
// Ported from dequantize_row_q2_0 in llama.cpp's ggml/src/ggml-quants.c and
// block_q2_0 in ggml/src/ggml-common.h (MIT). The unpacking, a shift by 0,
// 2, 4 and 6 of each byte and then minus one, is the one llama.cpp's Metal
// backend uses in dequantize_q2_0_t4 (ggml/src/ggml-metal/kernels/
// dequantize.h), and the 64-bit row offset follows its mul_mv kernels.
//
// This is the plain version the correctness suite pins down. It is not
// tuned: no vector loads, no tiling, one row per thread.

#include <metal_stdlib>
using namespace metal;

// Must match `MatvecParams` in src/metal.rs.
struct Params {
    uint rows;
    uint cols;
};

static inline float half_le(const device uchar* p) {
    ushort bits = ushort(p[0]) | ushort(ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

kernel void matvec_q2_0(const device uchar* weights [[buffer(0)]],
                        const device float* input   [[buffer(1)]],
                        device float*       output  [[buffer(2)]],
                        constant Params&    p       [[buffer(3)]],
                        uint                row     [[thread_position_in_grid]])
{
    if (row >= p.rows) {
        return;
    }
    const uint blocks = p.cols / 64u;
    // 64-bit: a large tensor's byte offset does not fit in 32 bits.
    const device uchar* block = weights + ulong(row) * ulong(blocks) * 18ul;

    float sum = 0.0f;
    for (uint b = 0u; b < blocks; b++, block += 18) {
        const float d = half_le(block);
        const device float* x = input + b * 64u;
        float acc = 0.0f;
        for (uint j = 0u; j < 16u; j++) {
            const uint codes = block[2u + j];
            acc += float(int((codes >> 0u) & 3u) - 1) * x[4u * j + 0u];
            acc += float(int((codes >> 2u) & 3u) - 1) * x[4u * j + 1u];
            acc += float(int((codes >> 4u) & 3u) - 1) * x[4u * j + 2u];
            acc += float(int((codes >> 6u) & 3u) - 1) * x[4u * j + 3u];
        }
        sum += d * acc;
    }
    output[row] = sum;
}
