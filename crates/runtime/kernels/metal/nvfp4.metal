// NVFP4 weights times a vector: output[r] = sum over c of W[r][c] * input[c].
//
// One thread computes one output row. A row is cols / 64 blocks, back to
// back; a block is 36 bytes, laid out as ggml's block_nvfp4. Its 64 values
// are four sub-blocks of 16, each with its own scale:
//
//   bytes 0-3    d, four UE4M3 scales, one per sub-block
//   bytes 4-35   64 four-bit codes, eight bytes per sub-block: in sub-block
//                s, the low nibble of its byte j is value 16*s + j and the
//                high nibble is value 16*s + 8 + j
//
// A code is an E2M1 float: a sign bit, then three bits that select one of
// 0, 0.5, 1, 1.5, 2, 3, 4, 6. A scale is an unsigned float with four
// exponent bits (bias 7) and three mantissa bits. A weight is the E2M1
// value times its sub-block's scale.
//
// ggml keeps the E2M1 table doubled, so that it holds whole numbers, and
// halves the scale to make up for it. This kernel does the same, so that a
// weight is formed from the same two factors as in ggml: the table is
// kvalues_mxfp4 from ggml/src/ggml-common.h, the scale decode is
// ggml_ue4m3_to_fp32 from ggml/src/ggml-impl.h, and the loop is
// dequantize_row_nvfp4 from ggml/src/ggml-quants.c, all in llama.cpp (MIT).
// The scale is built from its bits, as ue4m3_to_fp32 does in llama.cpp's
// Metal backend (ggml/src/ggml-metal/kernels/common.h), with the exponent
// one lower for the halving; the table's declaration and the 64-bit row
// offset follow that backend too. As in its kernel_mul_mv_nvfp4_f32 and in
// MLX's qdot (mlx/backend/metal/kernels/fp_quantized.h), the scale
// multiplies a sub-block's sum once, not every weight.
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

// Half of the UE4M3 scale. With exponent bits e and mantissa bits m, the
// scale is m * 2^-9 when e is 0 and (1 + m/8) * 2^(e - 7) otherwise. As in
// ggml, 0x7F (the NaN pattern) decodes as 0 and the top bit is ignored.
static inline float ue4m3_half(uint x) {
    if (x == 0u || x == 0x7Fu) {
        return 0.0f;
    }
    const uint e = (x >> 3u) & 0xFu;
    const uint m = x & 0x7u;
    if (e == 0u) {
        return float(m) * (1.0f / 1024.0f);
    }
    // (1 + m/8) * 2^(e - 8): float exponent field e - 8 + 127, and m as the
    // top three mantissa bits.
    return as_type<float>(((e + 119u) << 23u) | (m << 20u));
}

kernel void matvec_nvfp4(const device uchar* weights [[buffer(0)]],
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
    const device uchar* block = weights + ulong(row) * ulong(blocks) * 36ul;

    float sum = 0.0f;
    for (uint b = 0u; b < blocks; b++, block += 36) {
        for (uint s = 0u; s < 4u; s++) {
            const float d = ue4m3_half(block[s]);
            const device uchar* qs = block + 4u + s * 8u;
            const device float* x = input + b * 64u + s * 16u;
            float acc = 0.0f;
            for (uint j = 0u; j < 8u; j++) {
                const uint codes = qs[j];
                acc += e2m1_doubled[codes & 0xFu] * x[j];
                acc += e2m1_doubled[codes >> 4u] * x[j + 8u];
            }
            sum += d * acc;
        }
    }
    output[row] = sum;
}
