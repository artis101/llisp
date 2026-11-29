// IQ2_S: blocks of 256 weights in 82 bytes, `half d; uchar qs[32];
// uchar signs[32]; uchar qh[8]; uchar scales[8]`. The grid index of the
// eight weights `l` (0 to 3) of 32-weight group `g` is ten bits: qs[4g + l]
// with bits 2l and 2l + 1 of qh[g] above it; their signs are the plain
// byte signs[4g + l], bit j for weight j. Scales as IQ2_XS. A weight is
// d * (0.5 + s) * 0.25 * grid value * sign. Needs iq2_s_grid.metal.
//
// Lane k takes the eight weights from 8k of every block, so the 32 lanes
// cover one block per step and none idles (sixteen to a lane measured no
// faster here). The decode follows ggml's kernel_mul_mv_iq2_s_f32
// (ggml-metal, mul_mv.metal, MIT).

kernel void matvec_iq2_s(device const uchar *w [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant MatvecParams &p [[buffer(3)]],
                         device const uint *ids [[buffer(4)]],
                         device const float *scales [[buffer(5)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_SLOT
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 82;
    const uint g = lane / 4;
    const uint high = 8 - 2 * (lane % 4);
    const uint nibble = 4 * ((lane / 2) % 2);
    device const uchar *r = w + ulong(row) * row_bytes;
    float sum = 0.0f;
    device const float *xb = x + 8 * lane;
    for (uint b = 0; b < blocks; b++, xb += 256) {
        float4 lo, hi;
        x8(xb, lo, hi);
        device const uchar *block = r + b * 82;
        const uint index = block[2 + lane] | ((uint(block[66 + g]) << high) & 0x300u);
        const uint2 grid = iq2s_grid[index];
        const uint signs = block[34 + lane];
        const uint s = (block[74 + g] >> nibble) & 15u;
        const float part = dot(lo, signed4(grid.x, signs)) + dot(hi, signed4(grid.y, signs >> 4));
        sum += half_even(block) * (0.5f + float(s)) * part;
    }
    sum *= 0.25f;
    write_row(y, row_scale, row, sum, lane);
}
