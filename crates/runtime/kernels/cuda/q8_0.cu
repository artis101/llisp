// Q8_0: blocks of 32 weights in 34 bytes, `half d; int8 qs[32]`.
// A weight is qs[i] * d.

extern "C" __global__ void matvec_q8_0(MATVEC_ARGS) {
    MATVEC_JOB
    const uint blocks = p.cols / 32;
    const uchar *r = w + (ulong)row * blocks * 34;
    MATVEC_EACH
        float sum = 0.0f;
        for (uint b = lane; b < blocks; b += LANES) {
            const uchar *q = r + b * 34;
            const float *xb = x + b * 32;
            float acc = 0.0f;
            for (uint i = 0; i < 32; i++) {
                acc += (float)(signed char)q[2 + i] * xb[i];
            }
            sum += half_at(q) * acc;
        }
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *q = row + (k / 32) * 34;
    const float d = half_at(q);
    const uchar *codes = q + 2 + k % 32;
    for (uint i = 0; i < 16; i++) {
        out[i] = (float)(signed char)codes[i] * d;
    }
}
