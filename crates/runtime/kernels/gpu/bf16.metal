// BF16: the top half of a float per weight. What the model's file keeps
// as plain floats with nothing in their low halves is kept here in half
// the memory, and gives the same numbers: a lane takes the runs of eight
// weights the kernel for plain floats takes, and adds them up as it does.

// Four weights from any even byte offset.
static inline float4 bf4(device const ushort *v) {
    const uint4 bits = uint4(ushort4(*(device const packed_ushort4 *)v)) << 16;
    return as_type<float4>(bits);
}

kernel void matvec_bf16(device const uchar *w [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant MatvecParams &p [[buffer(3)]],
                        device const uint *ids [[buffer(4)]],
                        device const float *scales [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB
    device const ushort *r = (device const ushort *)(w + ulong(row) * p.cols * 2);
    MATVEC_EACH
        float sum = 0.0f;
        for (uint i = lane * 8; i + 8 <= p.cols; i += LANES * 8) {
            float4 lo, hi;
            x8(x + i, lo, hi);
            sum += dot(lo, bf4(r + i)) + dot(hi, bf4(r + i + 4));
        }
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const ushort *v = (device const ushort *)row + k;
    for (uint i = 0; i < 4; i++) {
        out[i] = bf4(v + 4 * i);
    }
}
