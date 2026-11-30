// MXFP4: blocks of 32 weights in 17 bytes, `uchar e; uchar qs[16]`, byte
// j's low nibble weight j and its high nibble weight j + 16. A weight is
// kvalues_fp4[code] * 2^(e - 128). Needs fp4.cuh.
//
// Four lanes share a block, lane k of them bytes 4k to 4k + 3, so the 32
// lanes cover eight blocks per step. Blocks are 17 bytes, so the bytes are
// read one by one. After ggml's kernel_mul_mv_mxfp4_f32 (ggml-metal, MIT).
//
// decode16's sixteen weights are those ggml's dequantize_mxfp4 (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as mxfp4_block in
// quant/fp4.rs multiplies them.

// Half of what an E8M0 byte stands for, 2^(e - 128), as ggml has it: bytes
// 0 and 1 are f32 subnormals, which the device may flush to zero.
static __device__ __forceinline__ float e8m0_half(uint e) {
    return __uint_as_float(e < 2u ? 0x00200000u << e : (e - 1u) << 23);
}

// The four bytes at `qs`, read one by one, as a little-endian word.
static __device__ __forceinline__ uint bytes_at(const uchar *qs) {
    return (uint)qs[0] | ((uint)qs[1] << 8) | ((uint)qs[2] << 16) | ((uint)qs[3] << 24);
}

#ifndef MXFP4_ROWS
#define MXFP4_ROWS 4
#endif

// Blocks to a multiprocessor: see WARPS in common.cuh.
extern "C" __global__ void __launch_bounds__(WARPS * LANES, 8) matvec_mxfp4(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(MXFP4_ROWS)
    const uint blocks = p.cols / 32;
    const uint row_bytes = blocks * 17;
    const uint k = lane % 4;
    const uchar *r[MXFP4_ROWS];
    #pragma unroll
    for (int i = 0; i < MXFP4_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[MXFP4_ROWS];
        #pragma unroll
        for (int i = 0; i < MXFP4_ROWS; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 4; b < blocks; b += 8) {
            const float *xb = x + 32 * b + 4 * k;
            const float4 lo = X4(xb);
            const float4 hi = X4(xb + 16);
            #pragma unroll
            for (int i = 0; i < MXFP4_ROWS; i++) {
                const uchar *block = r[i] + b * 17;
                const uint q = bytes_at(block + 1 + 4 * k);
                const float part = dot(lo, e2m1(q, 0)) + dot(hi, e2m1(q, 1));
                sum[i] += e8m0_half(block[0]) * (part * E2M1_UNSCALE);
            }
        }
        write_rows<MXFP4_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are the low or the high nibbles of a block's sixteen
// bytes. The code is unscaled before the block's scale multiplies it, so
// that no product overflows that the decoder's does not.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 32) * 17;
    const float d = e8m0_half(block[0]);
    const uint h = (k % 32) / 16;
    for (uint i = 0; i < 4; i++) {
        const uint q = bytes_at(block + 1 + 4 * i);
        put4(out + 4 * i, (e2m1(q, h) * E2M1_UNSCALE) * d);
    }
}
