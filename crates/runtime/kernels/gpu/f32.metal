// F32: one float per weight. A lane takes runs of 32 weights.

kernel void matvec_f32(device const uchar *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant MatvecParams &p [[buffer(3)]],
                       device const uint *ids [[buffer(4)]],
                       device const float *scales [[buffer(5)]],
                       uint3 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_SLOT
    device const float *r = (device const float *)(w + ulong(row) * p.cols * 4);
    float sum = 0.0f;
    for (uint i = lane * 8; i + 8 <= p.cols; i += LANES * 8) {
        float4 lo, hi;
        x8(x + i, lo, hi);
        sum += dot(lo, float4(*(device const packed_float4 *)(r + i)))
             + dot(hi, float4(*(device const packed_float4 *)(r + i + 4)));
    }
    write_row(y, row_scale, row, sum, lane);
}
