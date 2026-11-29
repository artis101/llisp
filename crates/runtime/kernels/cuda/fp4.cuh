// The E2M1 codes of MXFP4 and NVFP4: a sign bit, two exponent bits and one
// mantissa bit, 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives. ggml
// keeps them doubled (kvalues_fp4) and halves the block scale to make up
// for it. The CUDA side of kernels/gpu/fp4.metal.
//
// The three magnitude bits of a code, put at bit 9 of a half, are its
// exponent and the top of its mantissa: the half is the doubled value
// times 2^-15 exactly (code 1 is the subnormal 2^-15). This is the decode
// of ggml's e2m1_dq1 (ggml-metal, mul_mv.metal, MIT), and the 2^15 is put
// back once per sum.

// The four codes in bits 4h .. 4h + 3 of each byte of `word`, doubled and
// times 2^-15, in byte order. Two codes at a time: those of bytes 0 and 2,
// then 1 and 3, as the low and high halves of a 32-bit word.
static __device__ __forceinline__ float2 e2m1_pair(uint codes) {
    const uint bits = ((codes & 0x00070007u) << 9) | ((codes & 0x00080008u) << 12);
    return make_float2(half_bits(bits & 0xffffu), half_bits(bits >> 16));
}

static __device__ __forceinline__ float4 e2m1(uint word, uint h) {
    const uint codes = word >> (4 * h);
    const float2 even = e2m1_pair(codes & 0x000f000fu);
    const float2 odd = e2m1_pair((codes >> 8) & 0x000f000fu);
    return make_float4(even.x, odd.x, even.y, odd.y);
}

#define E2M1_UNSCALE 32768.0f
