// MXFP4 weights times a vector: output[r] = sum over c of W[r][c] * input[c].
//
// One thread computes one output row. A row is cols / 32 blocks, back to
// back; a block is 17 bytes, laid out as ggml's block_mxfp4:
//
//   byte 0       e, an E8M0 scale: a bare exponent, meaning 2^(e - 127)
//   bytes 1-16   32 four-bit codes, two per byte: the low nibble of byte j
//                is value j, the high nibble is value j + 16
//
// A code is an E2M1 float: a sign bit, then three bits that select one of
// 0, 0.5, 1, 1.5, 2, 3, 4, 6. A weight is that value times the scale.
//
// ggml keeps the E2M1 table doubled, so that it holds whole numbers, and
// halves the scale to make up for it. This kernel does the same, so that a
// weight is formed from the same two factors as in ggml: the table is
// kvalues_mxfp4 from ggml/src/ggml-common.h, the scale decode is
// ggml_e8m0_to_fp32_half from ggml/src/ggml-impl.h, and the loop is
// dequantize_row_mxfp4 from ggml/src/ggml-quants.c, all in llama.cpp (MIT).
// As there, e = 255 is not treated as NaN. The table's declaration and the
// 64-bit row offset follow llama.cpp's Metal backend (ggml/src/ggml-metal/
// kernels/common.h and mul_mv.metal). As in its kernel_mul_mv_mxfp4_f32 and
// in MLX's qdot (mlx/backend/metal/kernels/fp_quantized.h), the scale
// multiplies a block's sum once, not every weight.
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

// E2M1 values, doubled.
constexpr constant static float e2m1_doubled[16] = {
    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f
};

// Half of the E8M0 scale: 2^(e - 128). For e of 0 and 1 that is below the
// smallest normal float and is written as a subnormal bit pattern.
static inline float e8m0_half(uint e) {
    const uint bits = e < 2u ? (0x00200000u << e) : ((e - 1u) << 23u);
    return as_type<float>(bits);
}

kernel void matvec_mxfp4(const device uchar* weights [[buffer(0)]],
                         const device float* input   [[buffer(1)]],
                         device float*       output  [[buffer(2)]],
                         constant Params&    p       [[buffer(3)]],
                         uint                row     [[thread_position_in_grid]])
{
    if (row >= p.rows) {
        return;
    }
    const uint blocks = p.cols / 32u;
    // 64-bit: a large tensor's byte offset does not fit in 32 bits.
    const device uchar* block = weights + ulong(row) * ulong(blocks) * 17ul;

    float sum = 0.0f;
    for (uint b = 0u; b < blocks; b++, block += 17) {
        const float d = e8m0_half(block[0]);
        const device float* x = input + b * 32u;
        float acc = 0.0f;
        for (uint j = 0u; j < 16u; j++) {
            const uint codes = block[1u + j];
            acc += e2m1_doubled[codes & 0xFu] * x[j];
            acc += e2m1_doubled[codes >> 4u] * x[j + 16u];
        }
        sum += d * acc;
    }
    output[row] = sum;
}
