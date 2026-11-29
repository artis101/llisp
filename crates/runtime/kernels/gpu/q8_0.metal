// Q8_0: blocks of 32 weights in 34 bytes, `half d; int8 qs[32]`.
// A weight is qs[i] * d.

kernel void matvec_q8_0(device const uchar *w [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant MatvecParams &p [[buffer(3)]],
                        device const uint *ids [[buffer(4)]],
                        device const float *scales [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_SLOT
    const uint blocks = p.cols / 32;
    device const uchar *r = w + ulong(row) * blocks * 34;
    float sum = 0.0f;
    for (uint b = lane; b < blocks; b += LANES) {
        device const uchar *q = r + b * 34;
        device const float *xb = x + b * 32;
        float acc = 0.0f;
        for (uint i = 0; i < 32; i++) {
            acc += float(char(q[2 + i])) * xb[i];
        }
        sum += half_at(q) * acc;
    }
    write_row(y, row_scale, row, sum, lane);
}
