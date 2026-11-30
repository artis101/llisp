// BF16: the top half of a float per weight. What the model's file keeps
// as plain floats with nothing in their low halves is kept here in half
// the memory, and gives the same numbers: a lane takes the weights the
// kernel for plain floats (f32.cu) takes, and adds them up as it does.

extern "C" __global__ void matvec_bf16(MATVEC_ARGS) {
    MATVEC_JOB
    const ushort *r = (const ushort *)w + (ulong)row * p.cols;
    MATVEC_EACH
        float sum = 0.0f;
        if (p.cols % 4 == 0) {
            for (uint u = lane; u < p.cols / 4; u += LANES) {
                sum += dot(widened4(r + 4 * u), x4(x + 4 * u));
            }
        } else {
            for (uint i = lane; i < p.cols; i += LANES) {
                sum += widened(r[i]) * x[i];
            }
        }
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const ushort *v = (const ushort *)row + k;
    for (uint i = 0; i < 16; i++) {
        out[i] = widened(v[i]);
    }
}
