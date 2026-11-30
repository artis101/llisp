// NVFP4: blocks of 64 weights in 36 bytes, `uchar d[4]; uchar qs[32]`:
// four runs of sixteen weights, run s scaled by the UE4M3 byte d[s] and
// coded in the eight bytes qs[8s ..], byte j's low nibble weight j of the
// run and its high nibble weight j + 8. A weight is kvalues_fp4[code] *
// ue4m3_half(d[s]). Needs fp4.cuh and tables.cuh.
//
// Eight lanes share a block, lane k of them half a run: run k / 2, bytes
// 4 (k % 2) to 4 (k % 2) + 3, read as one word. After ggml's
// kernel_mul_mv_nvfp4_f32 (ggml-metal, MIT).

// What a scale byte stands for is read from ue4m3_halves in tables.cuh.
static __device__ __forceinline__ float ue4m3_half(uint b) {
    return __uint_as_float(ue4m3_halves[b]);
}

#ifndef NVFP4_ROWS
#define NVFP4_ROWS 4
#endif

// Blocks to a multiprocessor: see WARPS in common.cuh.
extern "C" __global__ void __launch_bounds__(WARPS * LANES, 9) matvec_nvfp4(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(NVFP4_ROWS)
    const uint blocks = p.cols / 64;
    const uint row_bytes = blocks * 36;
    const uint k = lane % 8;
    const uint run = k / 2;
    const uchar *r[NVFP4_ROWS];
    #pragma unroll
    for (int i = 0; i < NVFP4_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[NVFP4_ROWS];
        #pragma unroll
        for (int i = 0; i < NVFP4_ROWS; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 8; b < blocks; b += 4) {
            const float *xb = x + 64 * b + 16 * run + 4 * (k % 2);
            const float4 lo = X4(xb);
            const float4 hi = X4(xb + 8);
            #pragma unroll
            for (int i = 0; i < NVFP4_ROWS; i++) {
                const uchar *block = r[i] + b * 36;
                const uint q = *(const uint *)(block + 4 + 4 * k);
                const float part = dot(lo, e2m1(q, 0)) + dot(hi, e2m1(q, 1));
                sum[i] += ue4m3_half(block[run]) * (part * E2M1_UNSCALE);
            }
        }
        write_rows<NVFP4_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are one run.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 64) * 36;
    const uint run = (k % 64) / 16;
    const uint *q = (const uint *)(block + 4 + 8 * run);
    const float scale = ue4m3_half(block[run]) * E2M1_UNSCALE;
    put4(out, e2m1(q[0], 0) * scale);
    put4(out + 4, e2m1(q[1], 0) * scale);
    put4(out + 8, e2m1(q[0], 1) * scale);
    put4(out + 12, e2m1(q[1], 1) * scale);
}
