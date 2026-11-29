// F16: IEEE halves, a row after the other.

extern "C" __global__ void matvec_f16(MATVEC_ARGS) {
    MATVEC_JOB
    const uchar *r = w + (ulong)row * p.cols * 2;
    MATVEC_EACH
        float sum = 0.0f;
        if (((size_t)r & 7) == 0 && p.cols % 4 == 0) {
            // Four halves to a read, and their four inputs to another.
            for (uint u = lane; u < p.cols / 4; u += LANES) {
                const ulong four = ((const ulong *)r)[u];
                const float4 v = make_float4(
                    half_bits((uint)four & 0xffffu), half_bits((uint)(four >> 16) & 0xffffu),
                    half_bits((uint)(four >> 32) & 0xffffu), half_bits((uint)(four >> 48)));
                sum += dot(v, x4(x + 4 * u));
            }
        } else {
            for (uint i = lane; i < p.cols; i += LANES) {
                sum += half_even(r + 2 * i) * x[i];
            }
        }
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *at = row + 2 * k;
    // Four halves to a read where the row lies so: a quarter of the reads.
    if (((size_t)at & 7) == 0) {
        for (uint i = 0; i < 4; i++) {
            const ulong four = ((const ulong *)at)[i];
            out[4 * i] = half_bits((uint)four & 0xffffu);
            out[4 * i + 1] = half_bits((uint)(four >> 16) & 0xffffu);
            out[4 * i + 2] = half_bits((uint)(four >> 32) & 0xffffu);
            out[4 * i + 3] = half_bits((uint)(four >> 48));
        }
        return;
    }
    for (uint i = 0; i < 16; i++) {
        out[i] = half_even(at + 2 * i);
    }
}
