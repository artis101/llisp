// F16: one half per weight, no blocks. A lane takes runs of 32 weights so
// that neighbouring lanes read neighbouring memory.

kernel void matvec_f16(device const uchar *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant MatvecParams &p [[buffer(3)]],
                       device const uint *ids [[buffer(4)]],
                       device const float *scales [[buffer(5)]],
                       uint3 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB
    const uint runs = p.cols / 32;
    device const half *r = (device const half *)(w + ulong(row) * p.cols * 2);
    MATVEC_EACH
        float sum = 0.0f;
        for (uint b = lane; b < runs; b += LANES) {
            device const half *q = r + b * 32;
            device const float *xb = x + b * 32;
            float acc = 0.0f;
            for (uint i = 0; i < 32; i++) {
                acc += float(q[i]) * xb[i];
            }
            sum += acc;
        }
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const half *v = (device const half *)row + k;
    for (uint i = 0; i < 4; i++) {
        out[i] = float4(*(device const packed_half4 *)(v + 4 * i));
    }
}
