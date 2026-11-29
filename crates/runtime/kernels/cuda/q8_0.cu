// Q8_0: blocks of 32 weights in 34 bytes, `half d; int8 qs[32]`.
// A weight is qs[i] * d.

// The eight codes at `q`, as two words, in as few reads as where they lie
// allows: a read is what a row's time goes on.
static __device__ __forceinline__ void codes8(const uchar *q, uint &lo, uint &hi) {
    const size_t at = (size_t)q;
    if ((at & 3) == 0) {
        lo = ((const uint *)q)[0];
        hi = ((const uint *)q)[1];
    } else if ((at & 1) == 0) {
        const uint a = *(const ushort *)q;
        const uint b = *(const uint *)(q + 2);
        const uint c = *(const ushort *)(q + 6);
        lo = a | (b << 16);
        hi = (b >> 16) | (c << 16);
    } else {
        lo = (uint)q[0] | ((uint)q[1] << 8) | ((uint)q[2] << 16) | ((uint)q[3] << 24);
        hi = (uint)q[4] | ((uint)q[5] << 8) | ((uint)q[6] << 16) | ((uint)q[7] << 24);
    }
}

// A lane takes a quarter of a block at a time: eight codes and eight
// inputs, in four reads or five, and the block's scale.
extern "C" __global__ void matvec_q8_0(MATVEC_ARGS) {
    MATVEC_JOB
    const uint units = p.cols / 8;
    const uchar *r = w + (ulong)row * (p.cols / 32) * 34;
    MATVEC_EACH
        float sum = 0.0f;
        for (uint u = lane; u < units; u += LANES) {
            const uchar *q = r + (u / 4) * 34;
            uint lo, hi;
            codes8(q + 2 + 8 * (u % 4), lo, hi);
            float4 x0, x1;
            x8(x + 8 * u, x0, x1);
            sum += half_at(q) * (dot(sbytes4(lo), x0) + dot(sbytes4(hi), x1));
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
