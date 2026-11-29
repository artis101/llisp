// Q6_K: blocks of 256 weights in 210 bytes, `uchar ql[128]; uchar qh[64];
// char scales[16]; half d`. The block is two halves of 128 weights. In
// half n, byte l of qh[32n..] (l from 0 to 31) holds the top two bits of
// weights l, l + 32, l + 64 and l + 96, from the bottom up; their low four
// bits are the low nibbles of ql[64n + l] and ql[64n + 32 + l], then the
// high nibbles of the same. Sixteen weights share a scale. A weight is
// d * scale * (code - 32).
//
// Sixteen lanes share a block, so the 32 lanes cover two blocks per step.
// Lane k of the sixteen takes the four weights from l = 4 (k % 8) of each
// quarter of half k / 8: a 32-bit word of ql for each pair of quarters
// and one of qh. As in ggml's kernel_mul_mv_q6_K_f32 (ggml-metal,
// mul_mv.metal, MIT), whose lane layout this follows, the 32 is taken off
// each code before the product. The block is not a multiple of four bytes
// long, so its words are read as 16-bit halves.

static inline uint u32_at(device const uchar *p) {
    return u16_at(p) | (u16_at(p + 2) << 16);
}

// Four codes from four low nibbles and four 2-bit top parts already in
// bits 4 and 5, less 32.
static inline float4 codes6(uint low, uint top) {
    return float4(as_type<uchar4>((low & 0x0f0f0f0fu) | (top & 0x30303030u))) - 32.0f;
}

kernel void matvec_q6_k(device const uchar *w [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant MatvecParams &p [[buffer(3)]],
                        device const uint *ids [[buffer(4)]],
                        device const float *scales [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_SLOT
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 210;
    const uint n = (lane / 8) % 2;
    const uint l = 4 * (lane % 8);
    device const uchar *r = w + ulong(row) * row_bytes;
    float sum = 0.0f;
    for (uint b = lane / 16; b < blocks; b += 2) {
        device const float *xb = x + 256 * b + 128 * n + l;
        const float4 x0 = float4(*(device const packed_float4 *)xb);
        const float4 x1 = float4(*(device const packed_float4 *)(xb + 32));
        const float4 x2 = float4(*(device const packed_float4 *)(xb + 64));
        const float4 x3 = float4(*(device const packed_float4 *)(xb + 96));
        device const uchar *block = r + b * 210;
        const uint q1 = u32_at(block + 64 * n + l);
        const uint q2 = u32_at(block + 64 * n + 32 + l);
        const uint qh = u32_at(block + 128 + 32 * n + l);
        device const char *sc = (device const char *)block + 192 + 8 * n + l / 16;
        const float part = dot(x0, codes6(q1, qh << 4)) * float(sc[0])
                         + dot(x1, codes6(q2, qh << 2)) * float(sc[2])
                         + dot(x2, codes6(q1 >> 4, qh)) * float(sc[4])
                         + dot(x3, codes6(q2 >> 4, qh >> 2)) * float(sc[6]);
        sum += half_even(block + 208) * part;
    }
    write_row(y, row_scale, row, sum, lane);
}
