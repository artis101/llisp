// Q4_0 weights times a vector: output[r] = sum over c of W[r][c] * input[c].
//
// One thread computes one output row. A row is cols / 32 blocks, back to
// back; a block is 18 bytes, laid out as ggml's block_q4_0:
//
//   bytes 0-1    d, an IEEE half, little-endian
//   bytes 2-17   32 four-bit codes, two per byte: the low nibble of byte j
//                is value j, the high nibble is value j + 16
//
// and a weight is (code - 8) * d. Blocks are 18 bytes, so d is not aligned
// and is assembled from its two bytes rather than read through a half*.
//
// This is the plain version the correctness suite pins down. It is not
// tuned: no vector loads, no tiling, one row per thread.

#include <metal_stdlib>
using namespace metal;

// Must match `Q4_0Params` in src/metal.rs.
struct Params {
    uint rows;
    uint cols;
};

static inline float half_le(const device uchar* p) {
    ushort bits = ushort(p[0]) | ushort(ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

kernel void matvec_q4_0(const device uchar* weights [[buffer(0)]],
                        const device float* input   [[buffer(1)]],
                        device float*       output  [[buffer(2)]],
                        constant Params&    p       [[buffer(3)]],
                        uint                row     [[thread_position_in_grid]])
{
    if (row >= p.rows) {
        return;
    }
    const uint blocks = p.cols / 32u;
    // 64-bit: a large tensor's byte offset does not fit in 32 bits.
    const device uchar* block = weights + ulong(row) * ulong(blocks) * 18ul;

    float sum = 0.0f;
    for (uint b = 0u; b < blocks; b++, block += 18) {
        const float d = half_le(block);
        const device float* x = input + b * 32u;
        float acc = 0.0f;
        for (uint j = 0u; j < 16u; j++) {
            const uint codes = block[2u + j];
            acc += float(int(codes & 0xFu) - 8) * x[j];
            acc += float(int(codes >> 4u) - 8) * x[j + 16u];
        }
        sum += d * acc;
    }
    output[row] = sum;
}
