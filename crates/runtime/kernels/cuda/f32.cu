// F32: plain floats, a row after the other.

extern "C" __global__ void matvec_f32(MATVEC_ARGS) {
    MATVEC_JOB
    const float *r = (const float *)w + (ulong)row * p.cols;
    MATVEC_EACH
        float sum = 0.0f;
        if (p.cols % 4 == 0) {
            // Four weights to a read where they lie so, and four inputs.
            // Four steps' reads at a time, then the steps in order: a
            // small matrix is a few rows waiting on one read after another.
            const uint fours = p.cols / 4;
            uint u = lane;
            for (; u + 3 * LANES < fours; u += 4 * LANES) {
                float4 wv[4], xv[4];
                #pragma unroll
                for (uint k = 0; k < 4; k++) {
                    wv[k] = x4(r + 4 * (u + k * LANES));
                    xv[k] = x4(x + 4 * (u + k * LANES));
                }
                #pragma unroll
                for (uint k = 0; k < 4; k++) {
                    sum += dot(wv[k], xv[k]);
                }
            }
            for (; u < fours; u += LANES) {
                sum += dot(x4(r + 4 * u), x4(x + 4 * u));
            }
        } else {
            for (uint i = lane; i < p.cols; i += LANES) {
                sum += r[i] * x[i];
            }
        }
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const float *v = (const float *)row + k;
    for (uint i = 0; i < 16; i++) {
        out[i] = v[i];
    }
}
