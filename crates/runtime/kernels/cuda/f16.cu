// F16: IEEE halves, a row after the other.

extern "C" __global__ void matvec_f16(MATVEC_ARGS) {
    MATVEC_JOB
    const uchar *r = w + (ulong)row * p.cols * 2;
    MATVEC_EACH
        float sum = 0.0f;
        for (uint i = lane; i < p.cols; i += LANES) {
            sum += half_even(r + 2 * i) * x[i];
        }
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    for (uint i = 0; i < 16; i++) {
        out[i] = half_even(row + 2 * (k + i));
    }
}
