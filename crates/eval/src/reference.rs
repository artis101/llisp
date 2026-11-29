//! CPU reference kernels. A GPU kernel is correct when it matches the
//! function here within tolerance, so these are written to be obviously
//! right and slow, and to follow ggml's own C line for line.
//!
//! The first kernel is a Q4_0 matrix times an f32 vector. Q4_0 is the
//! GGUF/ggml 4-bit tensor type. The layout and both ports below are taken
//! from llama.cpp (`ggml/src/ggml-common.h`, `ggml-quants.c`, `ggml-impl.h`,
//! `ggml.c`) as of master on 2026-11-28, and the C is quoted above each
//! port.
//!
//! Q2_0, NVFP4 and MXFP4 follow, ported the same way from llama.cpp at
//! commit `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`. Where the C does
//! something unexpected (a code the quantizer never writes, a scale that
//! saturates), the port does the same and says so, because a model file
//! holds what the C wrote.

use llisp_runtime::WeightFormat;

/// Values in one Q4_0 block.
///
/// From `ggml-common.h`:
///
/// ```c
/// typedef uint16_t ggml_half;
///
/// #define QK4_0 32
/// typedef struct {
///     ggml_half d;           // delta
///     uint8_t qs[QK4_0 / 2]; // nibbles / quants
/// } block_q4_0;
/// static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0 / 2, "wrong q4_0 block size/padding");
/// ```
pub const Q4_0_BLOCK: usize = 32;

/// Bytes in one Q4_0 block: `sizeof(ggml_half) + QK4_0 / 2` from the struct
/// quoted on [`Q4_0_BLOCK`]. Bytes 0..2 are the scale `d`, an IEEE half
/// float, little-endian as GGUF files are by default. Bytes 2..18 are `qs`.
pub const Q4_0_BLOCK_BYTES: usize = 2 + Q4_0_BLOCK / 2;

/// Widens an IEEE 754 half float, given as its bits, to f32. Every half is
/// exactly representable as an f32, so this never rounds.
///
/// ggml reads the scale with `GGML_FP16_TO_FP32`; this gives the same value
/// for every input (the tests check all 65,536 against a port of ggml's).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let magnitude = match exponent {
        // Zero and subnormals: mantissa * 2^-24, exact in f32.
        0 => (mantissa as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        // Infinity and NaN keep their payload.
        0x1f => 0x7f80_0000 | (mantissa << 13),
        // Normal: rebias the exponent from 15 to 127.
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// Narrows an f32 to IEEE 754 half float bits, rounding to nearest with ties
/// to even. Overflow gives infinity, underflow gives a subnormal or signed
/// zero, and every NaN becomes the quiet NaN `0x7e00` with the input's sign,
/// which is what ggml's `GGML_FP32_TO_FP16` returns.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let magnitude = bits & 0x7fff_ffff;

    if magnitude > 0x7f80_0000 {
        return sign | 0x7e00;
    }
    if magnitude == 0x7f80_0000 {
        return sign | 0x7c00;
    }

    let exponent = (magnitude >> 23) as i32 - 127;
    if exponent >= 16 {
        return sign | 0x7c00;
    }
    // Below 2^-25 everything rounds to zero; that covers f32 subnormals too.
    if exponent < -25 {
        return sign;
    }

    // The 24-bit significand with its leading one; the value is
    // significand * 2^(exponent - 23).
    let significand = (magnitude & 0x007f_ffff) | 0x0080_0000;
    // How many low bits do not fit. A normal half keeps 11 bits; a subnormal
    // half counts in units of 2^-24 and keeps fewer.
    let (shift, base) = if exponent >= -14 {
        (13, ((exponent + 15) as u32) << 10)
    } else {
        ((-exponent - 1) as u32, 0)
    };
    let kept = significand >> shift;
    let dropped = significand & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    // For a normal number `kept` still has the leading one at bit 10, which
    // adds one to the exponent field; subtract it back out.
    let mut out = if exponent >= -14 {
        base + kept - 0x0400
    } else {
        kept
    };
    // Rounding up may carry into the exponent, and from the largest finite
    // half into infinity. Both are the correct results.
    if dropped > half || (dropped == half && out & 1 == 1) {
        out += 1;
    }
    sign | out as u16
}

/// Quantizes f32 values to Q4_0 blocks, 32 values to 18 bytes. A port of
/// ggml's reference quantizer, the one that writes model files, so bytes
/// made here are the bytes a GGUF file would hold.
///
/// Each block stores `d = max / -8`, where `max` is the value of largest
/// magnitude with its sign, and each value as a 4-bit code `q` with
/// `value ≈ (q - 8) * d`.
///
/// # Panics
///
/// If `values.len()` is not a multiple of [`Q4_0_BLOCK`].
pub fn quantize_q4_0(values: &[f32]) -> Vec<u8> {
    // ggml-quants.c:
    //
    // void quantize_row_q4_0_ref(const float * GGML_RESTRICT x, block_q4_0 * GGML_RESTRICT y, int64_t k) {
    //     static const int qk = QK4_0;
    //
    //     assert(k % qk == 0);
    //
    //     const int nb = k / qk;
    //
    //     for (int i = 0; i < nb; i++) {
    //         float amax = 0.0f; // absolute max
    //         float max  = 0.0f;
    //
    //         for (int j = 0; j < qk; j++) {
    //             const float v = x[i*qk + j];
    //             if (amax < fabsf(v)) {
    //                 amax = fabsf(v);
    //                 max  = v;
    //             }
    //         }
    //
    //         const float d  = max / -8;
    //         const float id = d ? 1.0f/d : 0.0f;
    //
    //         y[i].d = GGML_FP32_TO_FP16(d);
    //
    //         for (int j = 0; j < qk/2; ++j) {
    //             const float x0 = x[i*qk + 0    + j]*id;
    //             const float x1 = x[i*qk + qk/2 + j]*id;
    //
    //             const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
    //             const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));
    //
    //             y[i].qs[j]  = xi0;
    //             y[i].qs[j] |= xi1 << 4;
    //         }
    //     }
    // }
    assert!(
        values.len().is_multiple_of(Q4_0_BLOCK),
        "Q4_0 needs a multiple of {Q4_0_BLOCK} values, got {}",
        values.len()
    );

    let mut out = Vec::with_capacity(values.len() / Q4_0_BLOCK * Q4_0_BLOCK_BYTES);
    for block in values.as_chunks::<Q4_0_BLOCK>().0 {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in block {
            if amax < v.abs() {
                amax = v.abs();
                max = v;
            }
        }

        // `id` comes from the unrounded f32 `d`, as in the C, not from the
        // half that is stored.
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());

        let (low, high) = block.split_at(Q4_0_BLOCK / 2);
        for (&v0, &v1) in low.iter().zip(high) {
            // The cast truncates toward zero, like the C cast to int8_t.
            let xi0 = ((v0 * id + 8.5) as i8).min(15) as u8;
            let xi1 = ((v1 * id + 8.5) as i8).min(15) as u8;
            out.push(xi0 | (xi1 << 4));
        }
    }
    out
}

/// Expands Q4_0 blocks back to f32, 18 bytes to 32 values. A port of ggml's
/// `dequantize_row_q4_0`.
///
/// In byte `j` of `qs`, the low nibble is value `j` of the block and the
/// high nibble is value `j + 16`. Each value is `(nibble - 8) * d`.
///
/// # Panics
///
/// If `blocks.len()` is not a multiple of [`Q4_0_BLOCK_BYTES`].
pub fn dequantize_q4_0(blocks: &[u8]) -> Vec<f32> {
    // ggml-quants.c:
    //
    // void dequantize_row_q4_0(const block_q4_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    //     static const int qk = QK4_0;
    //
    //     assert(k % qk == 0);
    //
    //     const int nb = k / qk;
    //
    //     for (int i = 0; i < nb; i++) {
    //         const float d = GGML_FP16_TO_FP32(x[i].d);
    //
    //         for (int j = 0; j < qk/2; ++j) {
    //             const int x0 = (x[i].qs[j] & 0x0F) - 8;
    //             const int x1 = (x[i].qs[j] >>   4) - 8;
    //
    //             y[i*qk + j + 0   ] = x0*d;
    //             y[i*qk + j + qk/2] = x1*d;
    //         }
    //     }
    // }
    assert!(
        blocks.len().is_multiple_of(Q4_0_BLOCK_BYTES),
        "Q4_0 data must be whole {Q4_0_BLOCK_BYTES}-byte blocks, got {} bytes",
        blocks.len()
    );

    let mut out = Vec::with_capacity(blocks.len() / Q4_0_BLOCK_BYTES * Q4_0_BLOCK);
    for block in blocks.as_chunks::<Q4_0_BLOCK_BYTES>().0 {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..];
        out.extend(qs.iter().map(|&q| (i32::from(q & 0x0f) - 8) as f32 * d));
        out.extend(qs.iter().map(|&q| (i32::from(q >> 4) - 8) as f32 * d));
    }
    out
}

/// Multiplies a Q4_0 matrix by an f32 vector: `output[r]` is the sum over
/// `c` of `w[r][c] * input[c]`.
///
/// `weights` is row-major. Rows are contiguous and each is `cols / 32` whole
/// blocks, which is how ggml stores a 2-D tensor (`ggml.c`):
///
/// ```c
/// size_t ggml_row_size(enum ggml_type type, int64_t ne) {
///     assert(type >= 0);
///     assert(type < GGML_TYPE_COUNT);
///     assert(ne % ggml_blck_size(type) == 0);
///     return ggml_type_size(type)*ne/ggml_blck_size(type);
/// }
/// ```
///
/// Each weight is the f32 that [`dequantize_q4_0`] gives. The sum is carried
/// in f64, so the result does not depend on summation order to f32
/// precision and a GPU kernel can be compared against it whatever order it
/// adds in.
///
/// # Panics
///
/// If `cols` is not a multiple of [`Q4_0_BLOCK`], or `weights` or `input`
/// is not the size `rows` and `cols` imply.
pub fn matvec_q4_0(weights: &[u8], rows: usize, cols: usize, input: &[f32]) -> Vec<f32> {
    assert!(
        cols.is_multiple_of(Q4_0_BLOCK),
        "Q4_0 rows need a multiple of {Q4_0_BLOCK} columns, got {cols}"
    );
    let row_bytes = cols / Q4_0_BLOCK * Q4_0_BLOCK_BYTES;
    assert_eq!(
        weights.len(),
        rows * row_bytes,
        "weights must be {rows} rows of {row_bytes} bytes"
    );
    assert_eq!(input.len(), cols, "input must have one value per column");

    if row_bytes == 0 {
        return vec![0.0; rows];
    }
    weights
        .chunks_exact(row_bytes)
        .map(|row| {
            let mut sum = 0.0f64;
            let blocks = row.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter();
            for (block, x) in blocks.zip(input.as_chunks::<Q4_0_BLOCK>().0) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let (x_low, x_high) = x.split_at(Q4_0_BLOCK / 2);
                for ((&q, &x0), &x1) in block[2..].iter().zip(x_low).zip(x_high) {
                    // The weight is formed in f32, as dequantize does, and
                    // only then widened.
                    let w0 = (i32::from(q & 0x0f) - 8) as f32 * d;
                    let w1 = (i32::from(q >> 4) - 8) as f32 * d;
                    sum += f64::from(w0) * f64::from(x0);
                    sum += f64::from(w1) * f64::from(x1);
                }
            }
            sum as f32
        })
        .collect()
}

/// Values in one Q2_0 block.
///
/// From `ggml-common.h`:
///
/// ```c
/// #define QK2_0 64
/// typedef struct {
///     ggml_half d;              // delta (scale)
///     uint8_t qs[QK2_0 / 4];   // 2 bits per element
/// } block_q2_0;
/// static_assert(sizeof(block_q2_0) == sizeof(ggml_half) + QK2_0 / 4, "wrong q2_0 block size/padding");
/// ```
pub const Q2_0_BLOCK: usize = 64;

/// Bytes in one Q2_0 block. Bytes 0..2 are the scale `d`, an IEEE half
/// float, little-endian. Bytes 2..18 are `qs`, four 2-bit codes to a byte.
pub const Q2_0_BLOCK_BYTES: usize = 2 + Q2_0_BLOCK / 4;

/// Quantizes f32 values to Q2_0 blocks, 64 values to 18 bytes. A port of
/// ggml's reference quantizer.
///
/// Each block stores `d`, the largest magnitude in the block, and each
/// value as a 2-bit code `q` with `value ≈ (q - 1) * d`: the codes mean
/// `-d`, `0`, `+d` and `+2d`.
///
/// No value is larger than `d`, so `round(value / d)` is never 2 and this
/// quantizer never writes code 3. A file may still hold it, and
/// [`dequantize_q2_0`] decodes it.
///
/// `d` is stored as a half: a block whose largest magnitude is above 65504
/// gets an infinite scale, and one below 2^-25 gets zero.
///
/// # Panics
///
/// If `values.len()` is not a multiple of [`Q2_0_BLOCK`].
pub fn quantize_q2_0(values: &[f32]) -> Vec<u8> {
    // ggml-quants.c:
    //
    // void quantize_row_q2_0_ref(const float * GGML_RESTRICT x, block_q2_0 * GGML_RESTRICT y, int64_t k) {
    //     static const int qk = QK2_0;
    //
    //     assert(k % qk == 0);
    //
    //     const int nb = k / qk;
    //
    //     for (int i = 0; i < nb; i++) {
    //         // Compute scale as max absolute value in the block
    //         float amax = 0.0f;
    //         for (int j = 0; j < qk; j++) {
    //             const float a = fabsf(x[i*qk + j]);
    //             if (a > amax) amax = a;
    //         }
    //         const float d = amax;
    //         const float id = d > 0.0f ? 1.0f / d : 0.0f;
    //
    //         y[i].d = GGML_FP32_TO_FP16(d);
    //
    //         // Clear quant bytes
    //         for (int j = 0; j < qk / 4; ++j) {
    //             y[i].qs[j] = 0;
    //         }
    //
    //         // Encode 2-bit values: round(w/d) clamped to [-1, 2], then add 1
    //         // 00 (-1) = -scale, 01 (0) = 0, 10 (+1) = +scale, 11 (+2) = 2*scale
    //         for (int j = 0; j < qk; ++j) {
    //             const float w = x[i*qk + j];
    //             int q = (int)roundf(w * id) + 1;
    //             if (q < 0) q = 0;
    //             if (q > 3) q = 3;
    //             const int byte_index = j / 4;
    //             const int bit_offset = (j % 4) * 2;
    //             y[i].qs[byte_index] |= ((uint8_t)q << bit_offset);
    //         }
    //     }
    // }
    assert!(
        values.len().is_multiple_of(Q2_0_BLOCK),
        "Q2_0 needs a multiple of {Q2_0_BLOCK} values, got {}",
        values.len()
    );

    let mut out = Vec::with_capacity(values.len() / Q2_0_BLOCK * Q2_0_BLOCK_BYTES);
    for block in values.as_chunks::<Q2_0_BLOCK>().0 {
        let mut amax = 0.0f32;
        for &v in block {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };

        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());

        let mut qs = [0u8; Q2_0_BLOCK / 4];
        for (j, &w) in block.iter().enumerate() {
            // `round` goes half away from zero, like roundf.
            let q = ((w * id).round() as i32 + 1).clamp(0, 3);
            let byte_index = j / 4;
            let bit_offset = (j % 4) * 2;
            qs[byte_index] |= (q as u8) << bit_offset;
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Expands Q2_0 blocks back to f32, 18 bytes to 64 values. A port of ggml's
/// `dequantize_row_q2_0`.
///
/// Value `j` of a block is in byte `j / 4` of `qs`, at bits `2 * (j % 4)`
/// and up, so the first value of a byte is in its two lowest bits. Each
/// value is `(code - 1) * d`.
///
/// # Panics
///
/// If `blocks.len()` is not a multiple of [`Q2_0_BLOCK_BYTES`].
pub fn dequantize_q2_0(blocks: &[u8]) -> Vec<f32> {
    // ggml-quants.c:
    //
    // void dequantize_row_q2_0(const block_q2_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    //     static const int qk = QK2_0;
    //
    //     assert(k % qk == 0);
    //
    //     const int nb = k / qk;
    //
    //     for (int i = 0; i < nb; i++) {
    //         const float d = GGML_FP16_TO_FP32(x[i].d);
    //
    //         for (int j = 0; j < qk; ++j) {
    //             const int byte_index = j / 4;
    //             const int bit_offset = (j % 4) * 2;
    //             const uint8_t q = (x[i].qs[byte_index] >> bit_offset) & 0x03;
    //             // 00=-1, 01=0, 10=+1, 11=+2
    //             y[i*qk + j] = ((int)q - 1) * d;
    //         }
    //     }
    // }
    assert!(
        blocks.len().is_multiple_of(Q2_0_BLOCK_BYTES),
        "Q2_0 data must be whole {Q2_0_BLOCK_BYTES}-byte blocks, got {} bytes",
        blocks.len()
    );

    let mut out = Vec::with_capacity(blocks.len() / Q2_0_BLOCK_BYTES * Q2_0_BLOCK);
    for block in blocks.as_chunks::<Q2_0_BLOCK_BYTES>().0 {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..];
        for j in 0..Q2_0_BLOCK {
            let byte_index = j / 4;
            let bit_offset = (j % 4) * 2;
            let q = (qs[byte_index] >> bit_offset) & 0x03;
            out.push((i32::from(q) - 1) as f32 * d);
        }
    }
    out
}

/// What each 4-bit code of NVFP4 and MXFP4 stands for, times two. The codes
/// are E2M1 floats: a sign bit, two exponent bits and one mantissa bit,
/// with values 0, 0.5, 1, 1.5, 2, 3, 4 and 6 and their negatives. ggml
/// keeps them doubled so the table is whole numbers, and halves the scale
/// to make up for it.
///
/// Code 8 is negative zero, which the table holds as plain zero.
///
/// From `ggml-common.h`:
///
/// ```c
/// // e2m1 values (doubled), shared by MXFP4 and NVFP4
/// // ref: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
/// GGML_TABLE_BEGIN(int8_t, kvalues_fp4, 16)
///     0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
/// GGML_TABLE_END()
/// #define kvalues_mxfp4 kvalues_fp4
/// ```
pub const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The code whose value times the half scale `e` is nearest to `x`. A port
/// of ggml's `best_index_mxfp4`, which NVFP4 uses too.
///
/// A tie goes to the lower code, so a value halfway between two steps goes
/// to the one nearer zero, and zero is always code 0: the quantizers never
/// write code 8.
fn best_index_e2m1(x: f32, e: f32) -> u8 {
    // ggml-quants.c:
    //
    // static inline int best_index_mxfp4(float x, float e) {
    //     int best_index = 0;
    //     float best_err = fabsf(kvalues_mxfp4[0]*e - x);
    //     for (int i = 1; i < 16; i++) {
    //         float err = fabsf(kvalues_mxfp4[i]*e - x);
    //         if (err < best_err) {
    //             best_index = i;
    //             best_err = err;
    //         }
    //     }
    //     return best_index;
    // }
    let mut best_index = 0;
    let mut best_err = (f32::from(E2M1_DOUBLED[0]) * e - x).abs();
    for (i, &value) in E2M1_DOUBLED.iter().enumerate().skip(1) {
        let err = (f32::from(value) * e - x).abs();
        if err < best_err {
            best_index = i;
            best_err = err;
        }
    }
    best_index as u8
}

/// Values in one MXFP4 block.
///
/// From `ggml-common.h`:
///
/// ```c
/// #define QK_MXFP4 32
/// typedef struct {
///     uint8_t e; // E8M0
///     uint8_t qs[QK_MXFP4/2];
/// } block_mxfp4;
/// static_assert(sizeof(block_mxfp4) == sizeof(uint8_t) + QK_MXFP4/2, "wrong mxfp4 block size/padding");
/// ```
pub const MXFP4_BLOCK: usize = 32;

/// Bytes in one MXFP4 block. Byte 0 is the scale `e`, a power of two held
/// as its biased exponent (E8M0). Bytes 1..17 are `qs`, two 4-bit codes to
/// a byte.
pub const MXFP4_BLOCK_BYTES: usize = 1 + MXFP4_BLOCK / 2;

/// Half of what an E8M0 scale byte stands for: `2^(x - 128)`. The half goes
/// with the doubled values of [`E2M1_DOUBLED`].
///
/// A port of ggml's `ggml_e8m0_to_fp32_half`. Bytes 0 and 1 give 2^-128 and
/// 2^-127, which are subnormal f32s. Byte 255 is NaN in the MX
/// specification, and ggml's validator refuses a file that holds it, but
/// this decodes it as 2^127 like every other byte.
pub fn e8m0_to_f32_half(x: u8) -> f32 {
    // ggml-impl.h:
    //
    // // Equal to ggml_e8m0_to_fp32/2
    // // Useful with MXFP4 quantization since the E0M2 values are doubled
    // static inline float ggml_e8m0_to_fp32_half(uint8_t x) {
    //     uint32_t bits;
    //
    //     // For x < 2: use precomputed denormal patterns
    //     if (x < 2) {
    //         // 0x00200000 = 2^(-128), 0x00400000 = 2^(-127)
    //         bits = 0x00200000 << x;
    //     }
    //     // For x >= 2: normalized exponent adjustment
    //     else {
    //         // 0.5 * 2^(x-127) = 2^(x-128) = normalized with exponent (x-1)
    //         bits = (uint32_t)(x - 1) << 23;
    //     }
    //     // Note: NaNs are not handled here
    //
    //     float result;
    //     memcpy(&result, &bits, sizeof(float));
    //     return result;
    // }
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        (u32::from(x) - 1) << 23
    };
    f32::from_bits(bits)
}

/// Quantizes f32 values to MXFP4 blocks, 32 values to 17 bytes. A port of
/// ggml's reference quantizer.
///
/// With `k = floor(log2(amax))` for the block's largest magnitude `amax`,
/// the scale byte is `k - 2 + 127`, the half scale is `d = 2^(k - 3)`, and
/// each value becomes the code nearest to it among `E2M1_DOUBLED * d`.
///
/// The largest code is `12 * d = 1.5 * 2^k`, while `amax` may be anywhere
/// below `2^(k + 1)`: values in the top quarter of the range have no code
/// near them and come back as `1.5 * 2^k`, up to a quarter of `amax` out.
///
/// In the C, a block whose largest magnitude is below 2^-125 makes the
/// scale negative before the cast to `uint8_t`, which C leaves undefined.
/// Here the cast saturates and the scale byte is 0. An infinite value
/// likewise gives byte 255.
///
/// # Panics
///
/// If `values.len()` is not a multiple of [`MXFP4_BLOCK`].
pub fn quantize_mxfp4(values: &[f32]) -> Vec<u8> {
    // ggml-quants.c:
    //
    // void quantize_row_mxfp4_ref(const float * GGML_RESTRICT x, block_mxfp4 * GGML_RESTRICT y, int64_t k) {
    //     static const int qk = QK_MXFP4;
    //
    //     assert(k % qk == 0);
    //
    //     const int nb = k / qk;
    //
    //     for (int i = 0; i < nb; i++) {
    //         float amax = 0.0f; // absolute max
    //
    //         for (int j = 0; j < qk; j++) {
    //             const float v = x[i*qk + j];
    //
    //             if (amax < fabsf(v)) {
    //                 amax = fabsf(v);
    //             }
    //         }
    //
    //         const uint8_t e = amax > 0.0f ? (uint8_t) (floorf(log2f(amax)) - 2 + 127) : 0;
    //
    //         const float d = GGML_E8M0_TO_FP32_HALF(e);
    //
    //         y[i].e = e;
    //
    //         for (int j = 0; j < qk/2; ++j) {
    //             const uint8_t x0 = best_index_mxfp4(x[i*qk + 0    + j], d);
    //             const uint8_t x1 = best_index_mxfp4(x[i*qk + qk/2 + j], d);
    //
    //             y[i].qs[j]  = x0;
    //             y[i].qs[j] |= x1 << 4;
    //         }
    //     }
    // }
    assert!(
        values.len().is_multiple_of(MXFP4_BLOCK),
        "MXFP4 needs a multiple of {MXFP4_BLOCK} values, got {}",
        values.len()
    );

    let mut out = Vec::with_capacity(values.len() / MXFP4_BLOCK * MXFP4_BLOCK_BYTES);
    for block in values.as_chunks::<MXFP4_BLOCK>().0 {
        let mut amax = 0.0f32;
        for &v in block {
            if amax < v.abs() {
                amax = v.abs();
            }
        }

        let e = if amax > 0.0 {
            (amax.log2().floor() - 2.0 + 127.0) as u8
        } else {
            0
        };

        let d = e8m0_to_f32_half(e);

        out.push(e);

        let (low, high) = block.split_at(MXFP4_BLOCK / 2);
        for (&v0, &v1) in low.iter().zip(high) {
            let x0 = best_index_e2m1(v0, d);
            let x1 = best_index_e2m1(v1, d);
            out.push(x0 | (x1 << 4));
        }
    }
    out
}

/// Expands MXFP4 blocks back to f32, 17 bytes to 32 values. A port of
/// ggml's `dequantize_row_mxfp4`.
///
/// In byte `j` of `qs`, the low nibble is value `j` of the block and the
/// high nibble is value `j + 16`, as in Q4_0. Each value is
/// `E2M1_DOUBLED[nibble] * 2^(e - 128)`.
///
/// # Panics
///
/// If `blocks.len()` is not a multiple of [`MXFP4_BLOCK_BYTES`].
pub fn dequantize_mxfp4(blocks: &[u8]) -> Vec<f32> {
    // ggml-quants.c:
    //
    // void dequantize_row_mxfp4(const block_mxfp4 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    //     static const int qk = QK_MXFP4;
    //
    //     assert(k % qk == 0);
    //
    //     const int nb = k / qk;
    //
    //     for (int i = 0; i < nb; i++) {
    //         const float d = GGML_E8M0_TO_FP32_HALF(x[i].e);
    //
    //         for (int j = 0; j < qk/2; ++j) {
    //             const int8_t x0 = kvalues_mxfp4[x[i].qs[j] & 0x0F];
    //             const int8_t x1 = kvalues_mxfp4[x[i].qs[j] >>   4];
    //
    //             y[i*qk + j + 0   ] = x0*d;
    //             y[i*qk + j + qk/2] = x1*d;
    //         }
    //     }
    // }
    assert!(
        blocks.len().is_multiple_of(MXFP4_BLOCK_BYTES),
        "MXFP4 data must be whole {MXFP4_BLOCK_BYTES}-byte blocks, got {} bytes",
        blocks.len()
    );

    let mut out = Vec::with_capacity(blocks.len() / MXFP4_BLOCK_BYTES * MXFP4_BLOCK);
    for block in blocks.as_chunks::<MXFP4_BLOCK_BYTES>().0 {
        let d = e8m0_to_f32_half(block[0]);
        let qs = &block[1..];
        let value = |nibble: u8| f32::from(E2M1_DOUBLED[usize::from(nibble)]) * d;
        out.extend(qs.iter().map(|&q| value(q & 0x0f)));
        out.extend(qs.iter().map(|&q| value(q >> 4)));
    }
    out
}

/// Values in one NVFP4 block.
///
/// From `ggml-common.h`:
///
/// ```c
/// #define QK_NVFP4 64
/// #define QK_NVFP4_SUB 16  // sub-block size for per-group scales
/// typedef struct {
///     uint8_t d[QK_NVFP4/QK_NVFP4_SUB]; // UE4M3 scales (4 bytes, one per 16-element sub-block)
///     uint8_t qs[QK_NVFP4/2];           // packed 4-bit E2M1 values (32 bytes)
/// } block_nvfp4;
/// static_assert(sizeof(block_nvfp4) == sizeof(uint8_t)*(QK_NVFP4/QK_NVFP4_SUB) + QK_NVFP4/2, "wrong nvfp4 block size/padding");
/// ```
pub const NVFP4_BLOCK: usize = 64;

/// Values that share one scale inside an NVFP4 block: `QK_NVFP4_SUB`.
pub const NVFP4_SUB_BLOCK: usize = 16;

/// Bytes in one NVFP4 block. Bytes 0..4 are `d`, one UE4M3 scale for each
/// run of 16 values. Bytes 4..36 are `qs`, two 4-bit codes to a byte, eight
/// bytes for each run.
pub const NVFP4_BLOCK_BYTES: usize = NVFP4_BLOCK / NVFP4_SUB_BLOCK + NVFP4_BLOCK / 2;

/// `2^n` as an f32, for the exponents a UE4M3 scale uses. All are normal
/// f32s, so multiplying by one is exact, as C's `ldexpf` is.
fn exp2(n: i32) -> f32 {
    debug_assert!((-9..=8).contains(&n));
    f32::from_bits(((n + 127) as u32) << 23)
}

/// Half of what a UE4M3 scale byte stands for. UE4M3 is an unsigned float
/// in the low seven bits: four exponent bits with a bias of 7 and three
/// mantissa bits, with subnormals when the exponent bits are zero. The half
/// goes with the doubled values of [`E2M1_DOUBLED`].
///
/// A port of ggml's `ggml_ue4m3_to_fp32`. Bytes `0x00` and `0x7f` decode to
/// zero. The top bit is ignored, so `0x80..=0xfe` decode as `0x00..=0x7e`
/// do, but `0xff` is not caught by the `0x7f` test and decodes to 240.
pub fn ue4m3_to_f32(x: u8) -> f32 {
    // ggml-impl.h:
    //
    // // UE4M3: unsigned, 4 exp bits (bias=7), 3 mantissa bits
    // // Returns value * 0.5 to match kvalues_mxfp4 convention (kvalues = 2 * E2M1_float)
    // static inline float ggml_ue4m3_to_fp32(uint8_t x) {
    //     // TODO: reject invalid unsigned E4M3 scales instead of decoding NaN as zero or ignoring the sign bit.
    //     if (x == 0 || x == 0x7F) {
    //         return 0.0f;
    //     }
    //     int   exp = (x >> 3) & 0xF;
    //     int   man = x & 0x7;
    //     float raw;
    //     if (exp == 0) {
    //         raw = ldexpf((float) man, -9);
    //     } else {
    //         raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    //     }
    //     return raw * 0.5f;
    // }
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = i32::from(x >> 3) & 0xf;
    let man = x & 0x7;
    let raw = if exp == 0 {
        f32::from(man) * exp2(-9)
    } else {
        (1.0 + f32::from(man) / 8.0) * exp2(exp - 7)
    };
    raw * 0.5
}

/// Encodes a scale as UE4M3. A port of ggml's `ggml_fp32_to_ue4m3`, with
/// the shortcomings its own comment lists:
///
/// - Rounding is half up, not ties to even.
/// - The largest subnormal is 7 * 2^-9, and anything from there up to 2^-6
///   stays at 7: it does not round up into the first normal.
/// - Anything below about 2^-10 encodes as zero.
/// - Anything from 248 up encodes as `0x7e`, which is 448, though UE4M3
///   has six values from 256 to 416 that would be closer.
///
/// Zero, negative values and NaN encode as zero.
pub fn f32_to_ue4m3(x: f32) -> u8 {
    // ggml-impl.h:
    //
    // static inline uint8_t ggml_fp32_to_ue4m3(float x) {
    //     // TODO: use ties-to-even rounding, allow subnormal carry, and preserve finite values with exponent field 15.
    //     if (!(x > 0.0f)) {
    //         return 0;
    //     }
    //     if (x > 448.0f) {
    //         x = 448.0f;
    //     }
    //     uint32_t bits;
    //     memcpy(&bits, &x, 4);
    //     int fp32_exp  = ((bits >> 23) & 0xFF) - 127;
    //     int fp32_man  = (bits >> 20) & 0x7;
    //     int ue4m3_exp = fp32_exp + 7;
    //     if (ue4m3_exp <= 0) {
    //         // subnormal: value = man * 2^-9, man = round(x * 2^9)
    //         int man = (int) (x * 512.0f + 0.5f);
    //         if (man > 7) {
    //             man = 7;
    //         }
    //         if (man < 1) {
    //             return 0;
    //         }
    //         return (uint8_t) man;
    //     }
    //     if (ue4m3_exp >= 15) {
    //         return 0x7E;
    //     }
    //     int round_bit = (bits >> 19) & 1;
    //     int ue4m3_man = fp32_man + round_bit;
    //     if (ue4m3_man > 7) {
    //         ue4m3_man = 0;
    //         ue4m3_exp++;
    //         if (ue4m3_exp >= 15) {
    //             return 0x7E;
    //         }
    //     }
    //     return (uint8_t) ((ue4m3_exp << 3) | ue4m3_man);
    // }
    //
    // `!(x > 0.0f)` is true for NaN as well as for zero and below.
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let x = if x > 448.0 { 448.0 } else { x };
    let bits = x.to_bits();
    let fp32_exp = ((bits >> 23) & 0xff) as i32 - 127;
    let fp32_man = ((bits >> 20) & 0x7) as i32;
    let mut ue4m3_exp = fp32_exp + 7;
    if ue4m3_exp <= 0 {
        let mut man = (x * 512.0 + 0.5) as i32;
        if man > 7 {
            man = 7;
        }
        if man < 1 {
            return 0;
        }
        return man as u8;
    }
    if ue4m3_exp >= 15 {
        return 0x7e;
    }
    let round_bit = ((bits >> 19) & 1) as i32;
    let mut ue4m3_man = fp32_man + round_bit;
    if ue4m3_man > 7 {
        ue4m3_man = 0;
        ue4m3_exp += 1;
        if ue4m3_exp >= 15 {
            return 0x7e;
        }
    }
    ((ue4m3_exp << 3) | ue4m3_man) as u8
}

/// Quantizes f32 values to NVFP4 blocks, 64 values to 36 bytes. A port of
/// ggml's reference quantizer.
///
/// Each run of 16 values gets its own scale, `amax / 6` encoded as UE4M3,
/// so that the largest code, 6, lands on the run's largest magnitude
/// `amax`. Each value becomes the code nearest to it under the scale as
/// stored.
///
/// The scale is absolute, with nothing per tensor above it, so it has a
/// floor and a ceiling. A run whose `amax` is below about 6 * 2^-10 gets
/// scale zero and decodes to all zeros, and no value decodes to more than
/// `12 * 224 = 2688`.
///
/// # Panics
///
/// If `values.len()` is not a multiple of [`NVFP4_BLOCK`].
pub fn quantize_nvfp4(values: &[f32]) -> Vec<u8> {
    // ggml-quants.c:
    //
    // void quantize_row_nvfp4_ref(const float * GGML_RESTRICT x, block_nvfp4 * GGML_RESTRICT y, int64_t k) {
    //     static const int qk = QK_NVFP4;
    //     static const int qk_sub = QK_NVFP4_SUB;
    //     static const int n_sub = QK_NVFP4 / QK_NVFP4_SUB;
    //
    //     assert(k % qk == 0);
    //
    //     const int nb = k / qk;
    //
    //     for (int i = 0; i < nb; i++) {
    //         for (int s = 0; s < n_sub; s++) {
    //             const float * xb = x + i*qk + s*qk_sub;
    //
    //             float amax = 0.0f;
    //             for (int j = 0; j < qk_sub; j++) {
    //                 if (amax < fabsf(xb[j])) {
    //                     amax = fabsf(xb[j]);
    //                 }
    //             }
    //
    //             // UE4M3 scale: amax / 6.0 maps the max E2M1 value (6.0) to amax
    //             const uint8_t ue = ggml_fp32_to_ue4m3(amax / 6.0f);
    //             y[i].d[s] = ue;
    //             const float d = ggml_ue4m3_to_fp32(ue);
    //
    //             for (int j = 0; j < qk_sub/2; ++j) {
    //                 const uint8_t x0 = best_index_mxfp4(xb[0        + j], d);
    //                 const uint8_t x1 = best_index_mxfp4(xb[qk_sub/2 + j], d);
    //
    //                 y[i].qs[s*(qk_sub/2) + j] = x0 | (x1 << 4);
    //             }
    //         }
    //     }
    // }
    assert!(
        values.len().is_multiple_of(NVFP4_BLOCK),
        "NVFP4 needs a multiple of {NVFP4_BLOCK} values, got {}",
        values.len()
    );

    const N_SUB: usize = NVFP4_BLOCK / NVFP4_SUB_BLOCK;
    let mut out = Vec::with_capacity(values.len() / NVFP4_BLOCK * NVFP4_BLOCK_BYTES);
    for block in values.as_chunks::<NVFP4_BLOCK>().0 {
        let mut scales = [0u8; N_SUB];
        let mut qs = [0u8; NVFP4_BLOCK / 2];
        for (s, xb) in block.as_chunks::<NVFP4_SUB_BLOCK>().0.iter().enumerate() {
            let mut amax = 0.0f32;
            for &v in xb {
                if amax < v.abs() {
                    amax = v.abs();
                }
            }

            let ue = f32_to_ue4m3(amax / 6.0);
            scales[s] = ue;
            // The codes are chosen against the scale as stored, not as
            // asked for.
            let d = ue4m3_to_f32(ue);

            let (low, high) = xb.split_at(NVFP4_SUB_BLOCK / 2);
            for (j, (&v0, &v1)) in low.iter().zip(high).enumerate() {
                let x0 = best_index_e2m1(v0, d);
                let x1 = best_index_e2m1(v1, d);
                qs[s * (NVFP4_SUB_BLOCK / 2) + j] = x0 | (x1 << 4);
            }
        }
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qs);
    }
    out
}

/// Expands NVFP4 blocks back to f32, 36 bytes to 64 values. A port of
/// ggml's `dequantize_row_nvfp4`.
///
/// Run `s` of 16 values has its scale in byte `s` and its codes in the
/// eight bytes of `qs` from `8 * s`. In byte `j` of those eight, the low
/// nibble is value `j` of the run and the high nibble is value `j + 8`.
/// Each value is `E2M1_DOUBLED[nibble]` times the half scale.
///
/// # Panics
///
/// If `blocks.len()` is not a multiple of [`NVFP4_BLOCK_BYTES`].
pub fn dequantize_nvfp4(blocks: &[u8]) -> Vec<f32> {
    // ggml-quants.c:
    //
    // void dequantize_row_nvfp4(const block_nvfp4 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    //     static const int qk = QK_NVFP4;
    //     static const int qk_sub = QK_NVFP4_SUB;
    //     static const int n_sub = QK_NVFP4 / QK_NVFP4_SUB;
    //
    //     assert(k % qk == 0);
    //
    //     const int nb = k / qk;
    //
    //     for (int i = 0; i < nb; i++) {
    //         for (int s = 0; s < n_sub; s++) {
    //             const float d = ggml_ue4m3_to_fp32(x[i].d[s]);
    //             float * yb = y + i*qk + s*qk_sub;
    //
    //             for (int j = 0; j < qk_sub/2; ++j) {
    //                 const int8_t v0 = kvalues_mxfp4[x[i].qs[s*(qk_sub/2) + j] & 0x0F];
    //                 const int8_t v1 = kvalues_mxfp4[x[i].qs[s*(qk_sub/2) + j] >>   4];
    //
    //                 yb[j + 0       ] = v0*d;
    //                 yb[j + qk_sub/2] = v1*d;
    //             }
    //         }
    //     }
    // }
    assert!(
        blocks.len().is_multiple_of(NVFP4_BLOCK_BYTES),
        "NVFP4 data must be whole {NVFP4_BLOCK_BYTES}-byte blocks, got {} bytes",
        blocks.len()
    );

    let mut out = Vec::with_capacity(blocks.len() / NVFP4_BLOCK_BYTES * NVFP4_BLOCK);
    for block in blocks.as_chunks::<NVFP4_BLOCK_BYTES>().0 {
        let (scales, qs) = block.split_at(NVFP4_BLOCK / NVFP4_SUB_BLOCK);
        let runs = qs.as_chunks::<{ NVFP4_SUB_BLOCK / 2 }>().0;
        for (&scale, run) in scales.iter().zip(runs) {
            let d = ue4m3_to_f32(scale);
            let value = |nibble: u8| f32::from(E2M1_DOUBLED[usize::from(nibble)]) * d;
            out.extend(run.iter().map(|&q| value(q & 0x0f)));
            out.extend(run.iter().map(|&q| value(q >> 4)));
        }
    }
    out
}

/// Quantize `values` into `format`, as ggml's reference quantizer does.
pub fn quantize(format: WeightFormat, values: &[f32]) -> Vec<u8> {
    match format {
        WeightFormat::Q4_0 => quantize_q4_0(values),
        WeightFormat::Q2_0 => quantize_q2_0(values),
        WeightFormat::Nvfp4 => quantize_nvfp4(values),
        WeightFormat::Mxfp4 => quantize_mxfp4(values),
    }
}

/// Dequantize a whole number of `format` blocks.
pub fn dequantize(format: WeightFormat, blocks: &[u8]) -> Vec<f32> {
    match format {
        WeightFormat::Q4_0 => dequantize_q4_0(blocks),
        WeightFormat::Q2_0 => dequantize_q2_0(blocks),
        WeightFormat::Nvfp4 => dequantize_nvfp4(blocks),
        WeightFormat::Mxfp4 => dequantize_mxfp4(blocks),
    }
}

/// Weights in `format` times a vector, for any format with a dequantizer.
///
/// Returns each row's result and its magnitude, the sum of the absolute
/// values of its terms, which is what an error bound scales with. Both are
/// accumulated in f64 over weights formed in f32, as a kernel forms them.
pub fn matvec(
    format: WeightFormat,
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(cols % format.block_values(), 0, "ragged columns");
    assert_eq!(weights.len(), format.bytes(rows, cols), "weights length");
    assert_eq!(input.len(), cols, "input length");
    let row_bytes = format.bytes(1, cols);
    let mut results = Vec::with_capacity(rows);
    let mut magnitudes = Vec::with_capacity(rows);
    for row in weights.chunks(row_bytes.max(1)).take(rows) {
        let (mut sum, mut magnitude) = (0.0f64, 0.0f64);
        for (weight, x) in dequantize(format, row).iter().zip(input) {
            let term = f64::from(*weight) * f64::from(*x);
            sum += term;
            magnitude += term.abs();
        }
        results.push(sum as f32);
        magnitudes.push(magnitude as f32);
    }
    (results, magnitudes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ggml's own conversions (`ggml-impl.h`, after Maratyszcza/FP16),
    /// ported as an oracle for the hand-written ones above.
    ///
    /// ```c
    /// static inline float ggml_compute_fp16_to_fp32(ggml_fp16_t h) {
    ///     const uint32_t w = (uint32_t) h << 16;
    ///     const uint32_t sign = w & UINT32_C(0x80000000);
    ///     const uint32_t two_w = w + w;
    ///
    ///     const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    ///     const float exp_scale = 0x1.0p-112f;
    ///     const float normalized_value = fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
    ///
    ///     const uint32_t magic_mask = UINT32_C(126) << 23;
    ///     const float magic_bias = 0.5f;
    ///     const float denormalized_value = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;
    ///
    ///     const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    ///     const uint32_t result = sign |
    ///         (two_w < denormalized_cutoff ? fp32_to_bits(denormalized_value) : fp32_to_bits(normalized_value));
    ///     return fp32_from_bits(result);
    /// }
    /// ```
    fn ggml_fp16_to_fp32(h: u16) -> f32 {
        let w = u32::from(h) << 16;
        let sign = w & 0x8000_0000;
        let two_w = w.wrapping_add(w);
        let exp_offset = 0xE0u32 << 23;
        let exp_scale = f32::from_bits(0x0780_0000);
        let normalized = f32::from_bits((two_w >> 4) + exp_offset) * exp_scale;
        let magic_mask = 126u32 << 23;
        let denormalized = f32::from_bits((two_w >> 17) | magic_mask) - 0.5;
        let cutoff = 1u32 << 27;
        f32::from_bits(
            sign | if two_w < cutoff {
                denormalized.to_bits()
            } else {
                normalized.to_bits()
            },
        )
    }

    /// ```c
    /// static inline ggml_fp16_t ggml_compute_fp32_to_fp16(float f) {
    ///     const float scale_to_inf = 0x1.0p+112f;
    ///     const float scale_to_zero = 0x1.0p-110f;
    ///     float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    ///
    ///     const uint32_t w = fp32_to_bits(f);
    ///     const uint32_t shl1_w = w + w;
    ///     const uint32_t sign = w & UINT32_C(0x80000000);
    ///     uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    ///     if (bias < UINT32_C(0x71000000)) {
    ///         bias = UINT32_C(0x71000000);
    ///     }
    ///
    ///     base = fp32_from_bits((bias >> 1) + UINT32_C(0x07800000)) + base;
    ///     const uint32_t bits = fp32_to_bits(base);
    ///     const uint32_t exp_bits = (bits >> 13) & UINT32_C(0x00007C00);
    ///     const uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
    ///     const uint32_t nonsign = exp_bits + mantissa_bits;
    ///     return (sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign);
    /// }
    /// ```
    fn ggml_fp32_to_fp16(f: f32) -> u16 {
        let scale_to_inf = f32::from_bits(0x7780_0000);
        let scale_to_zero = f32::from_bits(0x0880_0000);
        let mut base = (f.abs() * scale_to_inf) * scale_to_zero;
        let w = f.to_bits();
        let shl1_w = w.wrapping_add(w);
        let sign = w & 0x8000_0000;
        let mut bias = shl1_w & 0xFF00_0000;
        if bias < 0x7100_0000 {
            bias = 0x7100_0000;
        }
        base += f32::from_bits((bias >> 1) + 0x0780_0000);
        let bits = base.to_bits();
        let exp_bits = (bits >> 13) & 0x0000_7C00;
        let mantissa_bits = bits & 0x0000_0FFF;
        let nonsign = exp_bits + mantissa_bits;
        ((sign >> 16)
            | if shl1_w > 0xFF00_0000 {
                0x7E00
            } else {
                nonsign
            }) as u16
    }

    /// A small deterministic generator, so the tests need no dependency.
    /// Values are uniform in [-1, 1).
    fn noise(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
            })
            .collect()
    }

    #[test]
    fn block_constants_match_the_struct() {
        assert_eq!(Q4_0_BLOCK, 32);
        assert_eq!(Q4_0_BLOCK_BYTES, 18);
    }

    #[test]
    fn hand_written_block_dequantizes_as_the_struct_says() {
        // d = 0.5 is half float 0x3800 (sign 0, exponent 14 = 2^-1, mantissa
        // 0), stored little-endian as 00 38. Then 16 bytes of qs. Byte j has
        // low nibble j and high nibble 15 - j, so no wrong reading of the
        // layout (swapped nibbles, or values interleaved as 2j, 2j+1) gives
        // the same answer.
        let block: [u8; 18] = [
            0x00, 0x38, // d
            0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, // qs[0..8]
            0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F, // qs[8..16]
        ];
        // Low nibbles 0..=15 are values 0..16: (j - 8) * 0.5.
        // High nibbles 15..=0 are values 16..32: (15 - j - 8) * 0.5.
        let expected: [f32; 32] = [
            -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5,
            3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0,
        ];
        assert_eq!(dequantize_q4_0(&block), expected);
    }

    #[test]
    fn hand_computed_block_quantizes_to_known_bytes() {
        // The value of largest magnitude is -4.0, so d = -4 / -8 = 0.5 and
        // every multiple of 0.5 from -4.0 to 3.5 is hit exactly: code
        // q = v / 0.5 + 8. These are the values of the block above, so the
        // quantizer must produce exactly its bytes.
        let values: Vec<f32> = (0..16)
            .map(|j| (j as f32 - 8.0) * 0.5)
            .chain((0..16).map(|j| (7.0 - j as f32) * 0.5))
            .collect();
        let expected: [u8; 18] = [
            0x00, 0x38, 0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, 0x78, 0x69, 0x5A, 0x4B,
            0x3C, 0x2D, 0x1E, 0x0F,
        ];
        assert_eq!(quantize_q4_0(&values), expected);
    }

    #[test]
    fn positive_maximum_gives_a_negative_scale_and_clamps() {
        // max = 8.0, so d = -1.0 (half 0xBC00) and the maximum itself maps
        // to code 0, which decodes to -8 * -1 = 8 exactly. Its mirror image
        // -8.0 wants code 16, which does not exist; it clamps to 15 and
        // comes back as -7.0, a whole |d| out. That is the format, not a
        // bug.
        let mut values = [0.0f32; 32];
        values[0] = 8.0;
        values[1] = -8.0;
        values[16] = 3.0;
        let bytes = quantize_q4_0(&values);
        assert_eq!(&bytes[..2], &[0x00, 0xBC]);
        // Value 0 is code 0 (low nibble), value 16 is 3 * -1 + 8 = 5 (high).
        assert_eq!(bytes[2], 0x50);
        // Value 1 is code 15, value 17 is 0.0, code 8.
        assert_eq!(bytes[3], 0x8F);
        let back = dequantize_q4_0(&bytes);
        assert_eq!(back[0], 8.0);
        assert_eq!(back[1], -7.0);
        assert_eq!(back[16], 3.0);
    }

    #[test]
    fn all_zero_block() {
        // max / -8 is -0.0, so the scale is stored as negative zero, 0x8000,
        // and every code is (int8_t)(0 * 0 + 8.5) = 8.
        let bytes = quantize_q4_0(&[0.0; 32]);
        let mut expected = [0x88u8; 18];
        expected[0] = 0x00;
        expected[1] = 0x80;
        assert_eq!(bytes, expected);
        assert!(dequantize_q4_0(&bytes).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn round_trip_stays_within_the_error_bound() {
        // Several blocks at different magnitudes, so each gets its own d.
        let mut values = noise(7, 32 * 64);
        for (i, block) in values.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let scale = 10f32.powi(i as i32 % 7 - 3);
            block.iter_mut().for_each(|v| *v *= scale);
        }
        let bytes = quantize_q4_0(&values);
        assert_eq!(bytes.len(), 64 * Q4_0_BLOCK_BYTES);
        let back = dequantize_q4_0(&bytes);
        assert_eq!(back.len(), values.len());

        let blocks = values.as_chunks::<32>().0.iter();
        let blocks = blocks.zip(back.as_chunks::<32>().0);
        for ((original, restored), raw) in blocks.zip(bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0) {
            let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]])).abs();
            let amax = original.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // The stored d is amax / 8 rounded to a half float: 11
            // significant bits, so within 2^-11 relative.
            assert!((d - amax / 8.0).abs() <= amax / 8.0 / 2048.0);
            // Rounding to the nearest code costs d / 2. The rounding of d
            // itself costs at most 8 * d * 2^-11 more, which the 0.51
            // covers. A value near amax with the sign opposite to max wants
            // code 16 and clamps to 15, which costs up to a whole d.
            let mut worst = 0.0f32;
            for (&a, &b) in original.iter().zip(restored) {
                let err = (a - b).abs();
                assert!(err <= d * 1.01, "error {err} above d = {d}");
                if a.abs() <= 7.0 * d {
                    assert!(err <= d * 0.51, "error {err} above d / 2 for {a}");
                }
                worst = worst.max(err);
            }
            // The codes are really used: a block of noise that decoded to
            // all zeros would pass the bound above when amax is small.
            assert!(worst > 0.0 && restored.iter().any(|&v| v != 0.0));
        }
    }

    #[test]
    fn quantize_matches_dequantize_on_exact_values() {
        // Anything dequantize produces is on the grid, so quantizing it
        // again must give the same bytes. That relies on each block holding
        // code 0 (-8 * d, the only value of magnitude 8 * |d|), which the
        // quantizer always assigns to the block's maximum.
        let bytes = quantize_q4_0(&noise(11, 32 * 8));
        for block in bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0 {
            assert!(block[2..].iter().any(|&q| q & 0x0f == 0 || q >> 4 == 0));
        }
        let again = quantize_q4_0(&dequantize_q4_0(&bytes));
        assert_eq!(again, bytes);
    }

    #[test]
    #[should_panic(expected = "multiple of 32")]
    fn quantize_rejects_a_partial_block() {
        quantize_q4_0(&[0.0; 31]);
    }

    #[test]
    #[should_panic(expected = "18-byte blocks")]
    fn dequantize_rejects_a_partial_block() {
        dequantize_q4_0(&[0; 17]);
    }

    #[test]
    fn f16_known_values() {
        let cases: [(u16, f32); 12] = [
            (0x0000, 0.0),
            (0x3C00, 1.0),
            (0xBC00, -1.0),
            (0x3800, 0.5),
            (0x4000, 2.0),
            (0xC000, -2.0),
            (0x3555, 0.333_251_95),
            (0x7BFF, 65504.0),
            (0x0400, 6.103_515_6e-5), // smallest normal, 2^-14
            (0x0001, 5.960_464_5e-8), // smallest subnormal, 2^-24
            (0x03FF, 6.097_555e-5),   // largest subnormal
            (0x3C01, 1.000_976_6),    // 1 + 2^-10
        ];
        for (bits, value) in cases {
            assert_eq!(f16_to_f32(bits), value, "{bits:#06x}");
            assert_eq!(f32_to_f16(value), bits, "{value}");
        }
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14));
    }

    #[test]
    fn f16_zero_infinity_and_nan() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x8000), 0.0);

        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);

        assert!(f16_to_f32(0x7E00).is_nan());
        assert!(f16_to_f32(0x7C01).is_nan());
        assert!(f16_to_f32(0xFFFF).is_nan());
        assert_eq!(f32_to_f16(f32::NAN), 0x7E00);
        assert_eq!(f32_to_f16(-f32::NAN), 0xFE00);
        // A signalling NaN with a payload that would shift out to zero must
        // not turn into infinity.
        assert_eq!(f32_to_f16(f32::from_bits(0x7F80_0001)), 0x7E00);
    }

    #[test]
    fn f16_rounds_to_nearest_even() {
        let ulp = 2f32.powi(-10); // spacing of halves in [1, 2)
        // Exactly halfway between 0x3C00 and 0x3C01: ties to the even one.
        assert_eq!(f32_to_f16(1.0 + ulp / 2.0), 0x3C00);
        // Halfway between 0x3C01 and 0x3C02: up to the even one.
        assert_eq!(f32_to_f16(1.0 + ulp * 1.5), 0x3C02);
        // Just either side of a tie.
        assert_eq!(
            f32_to_f16(f32::from_bits((1.0f32 + ulp / 2.0).to_bits() + 1)),
            0x3C01
        );
        assert_eq!(
            f32_to_f16(f32::from_bits((1.0f32 + ulp / 2.0).to_bits() - 1)),
            0x3C00
        );
        // Rounding up carries the mantissa into the exponent: just under 2.
        assert_eq!(f32_to_f16(f32::from_bits(2.0f32.to_bits() - 1)), 0x4000);
    }

    #[test]
    fn f16_overflow_and_underflow() {
        // 65520 is halfway between the largest half (65504) and 2^16; the
        // tie goes to even, which is infinity.
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(f32::from_bits(65520.0f32.to_bits() - 1)), 0x7BFF);
        assert_eq!(f32_to_f16(65536.0), 0x7C00);
        assert_eq!(f32_to_f16(f32::MAX), 0x7C00);
        assert_eq!(f32_to_f16(-65520.0), 0xFC00);

        // 2^-25 is halfway between zero and the smallest subnormal: to even,
        // which is zero. Anything above it rounds up.
        let tiny = 2f32.powi(-25);
        assert_eq!(f32_to_f16(tiny), 0x0000);
        assert_eq!(f32_to_f16(-tiny), 0x8000);
        assert_eq!(f32_to_f16(f32::from_bits(tiny.to_bits() + 1)), 0x0001);
        // 1.5 * 2^-24 is halfway between subnormals 1 and 2: to even, 2.
        assert_eq!(f32_to_f16(1.5 * 2f32.powi(-24)), 0x0002);
        // The largest subnormal rounds up into the smallest normal.
        assert_eq!(
            f32_to_f16(f32::from_bits(2f32.powi(-14).to_bits() - 1)),
            0x0400
        );
        // f32 subnormals and the smallest f32 normal are far below 2^-25.
        assert_eq!(f32_to_f16(f32::from_bits(1)), 0x0000);
        assert_eq!(f32_to_f16(-f32::from_bits(0x007F_FFFF)), 0x8000);
        assert_eq!(f32_to_f16(f32::MIN_POSITIVE), 0x0000);
    }

    #[test]
    fn f16_to_f32_matches_ggml_for_every_half() {
        for bits in 0..=u16::MAX {
            let ours = f16_to_f32(bits);
            let theirs = ggml_fp16_to_fp32(bits);
            if theirs.is_nan() {
                assert!(ours.is_nan(), "{bits:#06x}");
            } else {
                assert_eq!(ours.to_bits(), theirs.to_bits(), "{bits:#06x}");
                // And narrowing it again is lossless.
                assert_eq!(f32_to_f16(ours), bits, "{bits:#06x}");
            }
        }
    }

    #[test]
    fn f32_to_f16_matches_ggml_across_the_f32_range() {
        // A stride coprime to 2^32 walks bit patterns of every sign and
        // exponent, about 1.4 million of them.
        let mut bits = 0u32;
        for _ in 0..1_400_000 {
            let f = f32::from_bits(bits);
            assert_eq!(f32_to_f16(f), ggml_fp32_to_fp16(f), "{bits:#010x}");
            bits = bits.wrapping_add(3067);
        }
        // Every f32 next to a half or to a midpoint between two halves,
        // which is where a rounding mistake would show.
        for h in 0..0x7C00u16 {
            let lo = f64::from(f16_to_f32(h));
            let hi = f64::from(f16_to_f32(h + 1));
            let mid = ((lo + hi) / 2.0) as f32;
            for centre in [lo as f32, mid] {
                for step in -2i32..=2 {
                    let near = centre.to_bits().wrapping_add_signed(step);
                    for f in [f32::from_bits(near), -f32::from_bits(near)] {
                        assert_eq!(f32_to_f16(f), ggml_fp32_to_fp16(f), "{f:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn matvec_matches_a_plain_loop_over_dequantized_weights() {
        let (rows, cols) = (3, 64);
        let weights = quantize_q4_0(&noise(3, rows * cols));
        let input = noise(5, cols);
        let output = matvec_q4_0(&weights, rows, cols, &input);
        assert_eq!(output.len(), rows);

        let dense = dequantize_q4_0(&weights);
        for (r, &got) in output.iter().enumerate() {
            let mut sum = 0.0f32;
            let mut magnitude = 0.0f32;
            for c in 0..cols {
                sum += dense[r * cols + c] * input[c];
                magnitude += (dense[r * cols + c] * input[c]).abs();
            }
            // The f32 loop is the one that drifts; allow it its rounding.
            let tolerance = magnitude * cols as f32 * f32::EPSILON;
            assert!((got - sum).abs() <= tolerance, "row {r}: {got} vs {sum}");
            assert!(got != 0.0);
        }
    }

    #[test]
    fn matvec_on_a_hand_written_matrix() {
        // Two rows of one block each, d = 0.5 (00 38) and d = -1.0 (00 BC).
        // Row 0 has code 10 (weight 1.0) at column 0 and code 4 (weight
        // -2.0) at column 16; row 1 has code 5 (weight 3.0) at column 1 and
        // code 15 (weight -7.0) at column 31. Code 8 elsewhere is zero.
        let mut weights = [0x88u8; 36];
        weights[0..2].copy_from_slice(&[0x00, 0x38]);
        weights[2] = 0x4A;
        weights[18..20].copy_from_slice(&[0x00, 0xBC]);
        weights[21] = 0x85;
        weights[35] = 0xF8;
        let mut input = [100.0f32; 32];
        input[0] = 3.0;
        input[16] = 0.25;
        input[1] = 2.0;
        input[31] = -1.0;
        // Row 0: 1.0 * 3.0 + -2.0 * 0.25 = 2.5.
        // Row 1: 3.0 * 2.0 + -7.0 * -1.0 = 13.0.
        assert_eq!(matvec_q4_0(&weights, 2, 32, &input), [2.5, 13.0]);
    }

    #[test]
    fn matvec_keeps_precision_an_f32_sum_loses() {
        // One row of two blocks, both with d = -1. The terms are 2^27, 1, 1
        // and then -2^27. An f32 running sum drops both ones against 2^27
        // (its spacing there is 16) and ends at 0; the f64 sum ends at 2.
        let mut values = [0.0f32; 64];
        values[0] = 8.0;
        values[1] = 1.0;
        values[2] = 1.0;
        values[32] = 8.0;
        let weights = quantize_q4_0(&values);
        let mut input = [0.0f32; 64];
        input[0] = 16_777_216.0;
        input[1] = 1.0;
        input[2] = 1.0;
        input[32] = -16_777_216.0;
        assert_eq!(matvec_q4_0(&weights, 1, 64, &input), [2.0]);
    }

    #[test]
    fn matvec_with_no_rows_or_no_columns() {
        assert!(matvec_q4_0(&[], 0, 32, &[0.0; 32]).is_empty());
        assert_eq!(matvec_q4_0(&[], 2, 0, &[]), [0.0, 0.0]);
    }

    #[test]
    #[should_panic(expected = "multiple of 32 columns")]
    fn matvec_rejects_ragged_columns() {
        matvec_q4_0(&[0; 18], 1, 33, &[0.0; 33]);
    }

    #[test]
    #[should_panic(expected = "one value per column")]
    fn matvec_rejects_a_short_input() {
        matvec_q4_0(&[0; 18], 1, 32, &[0.0; 31]);
    }

    /// `2^n`, exact for every n an f32 can hold, subnormals included.
    fn pow2(n: i32) -> f32 {
        2f64.powi(n) as f32
    }

    #[test]
    fn block_constants_match_the_structs_and_the_runtime() {
        assert_eq!((Q2_0_BLOCK, Q2_0_BLOCK_BYTES), (64, 18));
        assert_eq!((NVFP4_BLOCK, NVFP4_BLOCK_BYTES), (64, 36));
        assert_eq!((MXFP4_BLOCK, MXFP4_BLOCK_BYTES), (32, 17));
        let ours = [
            (WeightFormat::Q4_0, Q4_0_BLOCK, Q4_0_BLOCK_BYTES),
            (WeightFormat::Q2_0, Q2_0_BLOCK, Q2_0_BLOCK_BYTES),
            (WeightFormat::Nvfp4, NVFP4_BLOCK, NVFP4_BLOCK_BYTES),
            (WeightFormat::Mxfp4, MXFP4_BLOCK, MXFP4_BLOCK_BYTES),
        ];
        assert_eq!(ours.len(), WeightFormat::ALL.len());
        for (format, values, bytes) in ours {
            assert_eq!(format.block_values(), values, "{}", format.name());
            assert_eq!(format.block_bytes(), bytes, "{}", format.name());
        }
    }

    #[test]
    fn q2_0_hand_written_block_dequantizes_as_the_struct_says() {
        // d = 0.5 is half float 0x3800, little-endian 00 38. Then 16 bytes
        // of qs, four codes each, first value in the lowest two bits. 0xE4
        // is 11 10 01 00 in binary: codes 0, 1, 2, 3 read from the low end,
        // and 3, 2, 1, 0 if wrongly read from the high end. The bytes are
        // all different in a way that also catches a wrong byte order.
        let block: [u8; 18] = [
            0x00, 0x38, // d
            0xE4, 0x1B, 0x00, 0x55, 0xAA, 0xFF, 0x4E, 0xB1, // qs[0..8]
            0x01, 0x40, 0x0C, 0x30, 0x02, 0x80, 0xE4, 0x1B, // qs[8..16]
        ];
        // Code 0 is -0.5, code 1 is 0, code 2 is 0.5, code 3 is 1.0.
        #[rustfmt::skip]
        let expected: [f32; 64] = [
            -0.5,  0.0,  0.5,  1.0, // E4: codes 0 1 2 3
             1.0,  0.5,  0.0, -0.5, // 1B: 3 2 1 0
            -0.5, -0.5, -0.5, -0.5, // 00: 0 0 0 0
             0.0,  0.0,  0.0,  0.0, // 55: 1 1 1 1
             0.5,  0.5,  0.5,  0.5, // AA: 2 2 2 2
             1.0,  1.0,  1.0,  1.0, // FF: 3 3 3 3
             0.5,  1.0, -0.5,  0.0, // 4E = 01 00 11 10: 2 3 0 1
             0.0, -0.5,  1.0,  0.5, // B1 = 10 11 00 01: 1 0 3 2
             0.0, -0.5, -0.5, -0.5, // 01: 1 0 0 0
            -0.5, -0.5, -0.5,  0.0, // 40: 0 0 0 1
            -0.5,  1.0, -0.5, -0.5, // 0C: 0 3 0 0
            -0.5, -0.5,  1.0, -0.5, // 30: 0 0 3 0
             0.5, -0.5, -0.5, -0.5, // 02: 2 0 0 0
            -0.5, -0.5, -0.5,  0.5, // 80: 0 0 0 2
            -0.5,  0.0,  0.5,  1.0, // E4
             1.0,  0.5,  0.0, -0.5, // 1B
        ];
        assert_eq!(dequantize_q2_0(&block), expected);
        assert_eq!(dequantize(WeightFormat::Q2_0, &block), expected);
    }

    #[test]
    fn q2_0_hand_computed_block_quantizes_to_known_bytes() {
        // The largest magnitude is 0.5, so d = 0.5 (00 38) and 1 / d = 2.
        // The code is round(w * 2) + 1, rounding halves away from zero:
        //   0.5 -> 2,  -0.5 -> 0,  0.0 -> 1,  0.25 -> round(0.5) = 1 -> 2,
        //   -0.25 -> round(-0.5) = -1 -> 0,  0.2 -> 1,  -0.2 -> 1,
        //   0.3 -> round(0.6) = 1 -> 2.
        let mut values = [0.0f32; 64];
        values[..8].copy_from_slice(&[0.5, -0.5, 0.0, 0.25, -0.25, 0.2, -0.2, 0.3]);
        // Codes 2 0 1 2 pack to 10 01 00 10 = 0x92, codes 0 1 1 2 to
        // 10 01 01 00 = 0x94, and four zeros to 01 01 01 01 = 0x55.
        let mut expected = [0x55u8; 18];
        expected[..4].copy_from_slice(&[0x00, 0x38, 0x92, 0x94]);
        assert_eq!(quantize_q2_0(&values), expected);
        assert_eq!(quantize(WeightFormat::Q2_0, &values), expected);
    }

    #[test]
    fn q2_0_all_zero_block() {
        // d = 0 is stored as positive zero, and with id = 0 every code is
        // round(0) + 1 = 1.
        let bytes = quantize_q2_0(&[0.0; 64]);
        let mut expected = [0x55u8; 18];
        expected[0] = 0x00;
        expected[1] = 0x00;
        assert_eq!(bytes, expected);
        assert!(dequantize_q2_0(&bytes).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q2_0_round_trip_stays_within_the_error_bound() {
        // Blocks from 1e-3 to 1e3 in size, all inside the range of a half.
        let mut values = noise(21, 64 * 56);
        for (i, block) in values.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let scale = 10f32.powi(i as i32 % 7 - 3);
            block.iter_mut().for_each(|v| *v *= scale);
        }
        let bytes = quantize_q2_0(&values);
        assert_eq!(bytes.len(), 56 * Q2_0_BLOCK_BYTES);
        let back = dequantize_q2_0(&bytes);
        assert_eq!(back.len(), values.len());

        let blocks = values.as_chunks::<64>().0.iter();
        let blocks = blocks.zip(back.as_chunks::<64>().0);
        for ((original, restored), raw) in blocks.zip(bytes.as_chunks::<Q2_0_BLOCK_BYTES>().0) {
            let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
            let amax = original.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // The stored d is amax rounded to a half float.
            assert!(d > 0.0 && (d - amax).abs() <= amax / 2048.0);
            // There are three levels, -d, 0 and d, so a value just under
            // d / 2 comes back as zero: the bound is d / 2, plus the
            // rounding of d.
            for (&a, &b) in original.iter().zip(restored) {
                let err = (a - b).abs();
                assert!(err <= d * 0.501, "error {err} above d / 2 = {}", d / 2.0);
            }
            // Code 3 is never written, and all three others are.
            let codes = |code: u8| {
                let qs = raw[2..].iter();
                qs.flat_map(|&q| (0..4).map(move |k| (q >> (2 * k)) & 3))
                    .filter(|&c| c == code)
                    .count()
            };
            assert_eq!(codes(3), 0);
            assert!(codes(0) > 0 && codes(1) > 0 && codes(2) > 0);
            assert!(restored.contains(&d) && restored.contains(&-d));
        }
    }

    #[test]
    fn q2_0_scale_outside_the_range_of_a_half() {
        // Below 2^-25 the scale rounds to zero. The codes are still chosen
        // against the unrounded scale (2 0 1 1 = 01 01 00 10 = 0x52), but
        // every one decodes to zero.
        let mut tiny = [0.0f32; 64];
        tiny[0] = 1e-9;
        tiny[1] = -1e-9;
        let bytes = quantize_q2_0(&tiny);
        assert_eq!(&bytes[..3], &[0x00, 0x00, 0x52]);
        assert!(dequantize_q2_0(&bytes).iter().all(|&v| v == 0.0));

        // Above 65504 the scale is infinite (00 7C). The largest values
        // decode to infinities and a zero decodes to 0 * inf, which is NaN.
        let mut large = [0.0f32; 64];
        large[0] = 1e5;
        large[1] = -1e5;
        let bytes = quantize_q2_0(&large);
        assert_eq!(&bytes[..3], &[0x00, 0x7C, 0x52]);
        let back = dequantize_q2_0(&bytes);
        assert_eq!(back[0], f32::INFINITY);
        assert_eq!(back[1], f32::NEG_INFINITY);
        assert!(back[2].is_nan());
    }

    #[test]
    fn mxfp4_hand_written_block_dequantizes_as_the_struct_says() {
        // e = 127 is 2^(127 - 127) = 1, of which the decoder takes half:
        // 0.5. Then 16 bytes of qs. Byte j has low nibble j and high nibble
        // 15 - j, so every code appears twice and no wrong reading of the
        // layout gives the same answer.
        let block: [u8; 17] = [
            0x7F, // e
            0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, // qs[0..8]
            0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F, // qs[8..16]
        ];
        // The table doubled is 0 1 2 3 4 6 8 12, then the same negated;
        // times 0.5 that is the E2M1 values themselves.
        #[rustfmt::skip]
        let expected: [f32; 32] = [
            // Low nibbles 0..=15 are values 0..16.
             0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
             0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            // High nibbles 15..=0 are values 16..32.
            -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5,  0.0,
             6.0,  4.0,  3.0,  2.0,  1.5,  1.0,  0.5,  0.0,
        ];
        assert_eq!(dequantize_mxfp4(&block), expected);
        assert_eq!(dequantize(WeightFormat::Mxfp4, &block), expected);

        // Quantizing those values gives the block back, except that zero is
        // always written as code 0 and never as code 8: the low nibble of
        // qs[8] and the high nibble of qs[7] change. The largest magnitude
        // is 6, floor(log2(6)) = 2, so e = 2 - 2 + 127 = 127.
        let mut requantized = block;
        requantized[8] = 0x07;
        requantized[9] = 0x70;
        assert_eq!(quantize_mxfp4(&expected), requantized);
        assert_eq!(quantize(WeightFormat::Mxfp4, &expected), requantized);
    }

    #[test]
    fn mxfp4_ties_go_to_the_code_nearer_zero() {
        // The largest magnitude is 6, so the half scale is 0.5 and the
        // levels are 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
        let mut values = [0.0f32; 32];
        values[0] = 6.0; // code 7
        values[1] = 0.25; // between 0 and 0.5: code 0
        values[2] = 2.5; // between 2 and 3: code 4
        values[3] = -2.5; // between -2 and -3: code 12
        values[4] = -0.25; // between 0 and -0.5: code 0, not 9
        values[5] = 5.0; // between 4 and 6: code 6
        let mut expected = [0u8; 17];
        expected[..7].copy_from_slice(&[0x7F, 0x07, 0x00, 0x04, 0x0C, 0x00, 0x06]);
        assert_eq!(quantize_mxfp4(&values), expected);
    }

    #[test]
    fn mxfp4_all_zero_block() {
        // amax = 0 takes the `: 0` branch for e, and zero is code 0.
        let bytes = quantize_mxfp4(&[0.0; 32]);
        assert_eq!(bytes, [0u8; 17]);
        assert!(dequantize_mxfp4(&bytes).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn e8m0_half_scale_at_its_edges() {
        // ggml_e8m0_to_fp32_half: bits = 0x00200000 << x below 2, which is
        // 2^-128 and 2^-127 as subnormals (the lowest bit of an f32 is
        // 2^-149, and 0x00200000 is bit 21). From 2 up the exponent field
        // is x - 1, which is 2^(x - 1 - 127).
        assert_eq!(e8m0_to_f32_half(0), pow2(-128));
        assert_eq!(e8m0_to_f32_half(1), pow2(-127));
        assert_eq!(e8m0_to_f32_half(2), pow2(-126));
        assert_eq!(e8m0_to_f32_half(2), f32::MIN_POSITIVE);
        assert_eq!(e8m0_to_f32_half(127), 0.5);
        assert_eq!(e8m0_to_f32_half(128), 1.0);
        assert_eq!(e8m0_to_f32_half(129), 2.0);
        assert_eq!(e8m0_to_f32_half(254), pow2(126));
        // 255 is NaN in the MX specification. ggml does not decode it
        // specially, it only refuses such a file when validating.
        assert_eq!(e8m0_to_f32_half(255), pow2(127));
        // Each step is a doubling, across the change of branch too.
        for x in 0..255u8 {
            assert_eq!(e8m0_to_f32_half(x + 1), 2.0 * e8m0_to_f32_half(x));
        }

        // Through a block: code 7 (12) low and code 9 (-1) high in qs[0].
        let mut block = [0u8; 17];
        block[1] = 0x97;
        let back = dequantize_mxfp4(&block);
        assert_eq!((back[0], back[16]), (12.0 * pow2(-128), -pow2(-128)));
        block[0] = 252;
        let back = dequantize_mxfp4(&block);
        assert_eq!((back[0], back[16]), (1.5 * pow2(127), -pow2(124)));
        // From e = 253 the largest codes are past the end of f32.
        block[0] = 254;
        let back = dequantize_mxfp4(&block);
        assert_eq!((back[0], back[16]), (f32::INFINITY, -pow2(126)));
    }

    #[test]
    fn mxfp4_quantizer_picks_the_scale_from_the_largest_value() {
        // e = floor(log2(amax)) - 2 + 127, and the half scale is
        // 2^(e - 128) = 2^(floor(log2(amax)) - 3): a power of two is 8 half
        // scales, code 6.
        let one_value = |v: f32| {
            let mut values = [0.0f32; 32];
            values[0] = v;
            let bytes = quantize_mxfp4(&values);
            (bytes[0], bytes[1], dequantize_mxfp4(&bytes)[0])
        };
        assert_eq!(one_value(1.0), (125, 0x06, 1.0));
        assert_eq!(one_value(-1.0), (125, 0x0E, -1.0));
        // The smallest magnitude with a scale that is not negative before
        // the cast, and the largest power of two.
        assert_eq!(one_value(pow2(-125)), (0, 0x06, pow2(-125)));
        assert_eq!(one_value(pow2(127)), (252, 0x06, pow2(127)));
        // 3 is 1.5 * 2^1, the top of the codes for its scale: code 7.
        assert_eq!(one_value(3.0), (126, 0x07, 3.0));
        // 3.9 has the same scale and no code above 3: it clamps.
        assert_eq!(one_value(3.9), (126, 0x07, 3.0));
        assert_eq!(one_value(-3.9), (126, 0x0F, -3.0));
    }

    /// The error an E2M1 code may have for a value `w` under half scale
    /// `d`. The levels are 0, 1, 2, 3, 4, 6, 8 and 12 times `d`: they are
    /// `d` apart up to `4d`, `2d` apart up to `8d`, then `4d` apart, and a
    /// value beyond `12d` clamps to it.
    fn assert_e2m1_error(w: f32, restored: f32, d: f32) {
        let a = w.abs();
        let bound = if a <= 4.0 * d {
            d / 2.0
        } else if a <= 8.0 * d {
            d
        } else if a <= 12.0 * d {
            2.0 * d
        } else {
            a - 12.0 * d
        };
        let err = (w - restored).abs();
        assert!(
            err <= bound * 1.001,
            "{w} came back as {restored}: error {err} above {bound} (d = {d})"
        );
        // Never the wrong sign.
        assert!(w * restored >= 0.0);
    }

    #[test]
    fn mxfp4_round_trip_stays_within_the_error_bound() {
        // Blocks from 1e-30 to 1e30 in size; the format is relative, so
        // tiny and huge blocks behave like any other.
        let sizes = [1e-30, 1e-3, 0.02, 1.0, 7.0, 300.0, 1e30f32];
        let mut values = noise(31, 32 * 70);
        for (i, block) in values.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            block.iter_mut().for_each(|v| *v *= sizes[i % sizes.len()]);
        }
        let bytes = quantize_mxfp4(&values);
        assert_eq!(bytes.len(), 70 * MXFP4_BLOCK_BYTES);
        let back = dequantize_mxfp4(&bytes);
        assert_eq!(back.len(), values.len());

        let mut clamped = 0;
        let blocks = values.as_chunks::<32>().0.iter();
        let blocks = blocks.zip(back.as_chunks::<32>().0);
        for ((original, restored), raw) in blocks.zip(bytes.as_chunks::<MXFP4_BLOCK_BYTES>().0) {
            let d = e8m0_to_f32_half(raw[0]);
            let amax = original.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // amax is in [2^k, 2^(k+1)) and d is 2^(k-3). The lower end is
            // loose by one bit in case log2f rounds a value just under a
            // power of two up to it.
            assert!(amax < 16.0 * d && amax >= 8.0 * d * (1.0 - f32::EPSILON));
            for (&a, &b) in original.iter().zip(restored) {
                assert_e2m1_error(a, b, d);
                // Even a clamped value is less than 4d out, a quarter of
                // the largest it could be.
                assert!((a - b).abs() < 4.0 * d);
                if a.abs() > 12.0 * d {
                    clamped += 1;
                }
            }
            assert!(restored.iter().any(|&v| v != 0.0));
            // Zero is never written as code 8.
            assert!(raw[1..].iter().all(|&q| q & 0x0f != 8 && q >> 4 != 8));
        }
        // The clamp really happens on ordinary data.
        assert!(clamped > 0);
    }

    #[test]
    fn nvfp4_hand_written_block_dequantizes_as_the_struct_says() {
        // Four scales, then four runs of eight bytes. The scales, with
        // exponent bits eeee and mantissa bits mmm in 0eeeemmm, value
        // (1 + m/8) * 2^(e - 7), of which the decoder takes half:
        //   0x38 = 0 0111 000: 1.0 * 2^0 = 1.0, half 0.5
        //   0x40 = 0 1000 000: 1.0 * 2^1 = 2.0, half 1.0
        //   0x30 = 0 0110 000: 1.0 * 2^-1 = 0.5, half 0.25
        //   0x3C = 0 0111 100: 1.5 * 2^0 = 1.5, half 0.75
        // In each run byte j holds value j in its low nibble and value
        // j + 8 in its high nibble. The runs use different patterns, so a
        // run read with another's scale or bytes gives a different answer.
        let block: [u8; 36] = [
            0x38, 0x40, 0x30, 0x3C, // d
            0x80, 0x91, 0xA2, 0xB3, 0xC4, 0xD5, 0xE6, 0xF7, // run 0
            0x0F, 0x1E, 0x2D, 0x3C, 0x4B, 0x5A, 0x69, 0x78, // run 1
            0x17, 0x17, 0x5D, 0x5D, 0x00, 0xFF, 0x08, 0x80, // run 2
            0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0F, // run 3
        ];
        // The table doubled is 0 1 2 3 4 6 8 12, then the same negated.
        #[rustfmt::skip]
        let expected: [f32; 64] = [
            // Run 0, times 0.5: low nibbles 0..=7, high nibbles 8..=15.
             0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
             0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            // Run 1, times 1.0: low nibbles 15..=8, high nibbles 0..=7.
            -12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.0,  0.0,
             0.0,  1.0,  2.0,  3.0,  4.0,  6.0,  8.0, 12.0,
            // Run 2, times 0.25: low nibbles 7 7 D D 0 F 8 0 are
            // 12 12 -6 -6 0 -12 0 0; high nibbles 1 1 5 5 0 F 0 8 are
            // 1 1 6 6 0 -12 0 0.
             3.0,  3.0, -1.5, -1.5,  0.0, -3.0,  0.0,  0.0,
             0.25, 0.25, 1.5,  1.5,  0.0, -3.0,  0.0,  0.0,
            // Run 3, times 0.75: low nibbles 1 3 5 7 9 B D F are
            // 1 3 6 12 -1 -3 -6 -12; high nibbles 2 4 6 8 A C E 0 are
            // 2 4 8 0 -2 -4 -8 0.
             0.75, 2.25, 4.5,  9.0, -0.75, -2.25, -4.5, -9.0,
             1.5,  3.0,  6.0,  0.0, -1.5, -3.0, -6.0,  0.0,
        ];
        assert_eq!(dequantize_nvfp4(&block), expected);
        assert_eq!(dequantize(WeightFormat::Nvfp4, &block), expected);

        // Quantizing those values gives the block back, except that zero is
        // always written as code 0 and never as code 8. The largest
        // magnitudes are 6, 12, 3 and 9; a sixth of each is 1, 2, 0.5 and
        // 1.5, which encode exactly to the four scale bytes above.
        let mut requantized = block;
        requantized[4] = 0x00; // run 0, byte 0, high nibble
        requantized[4 + 8 + 7] = 0x70; // run 1, byte 7, low nibble
        requantized[4 + 16 + 6] = 0x00; // run 2, byte 6, low nibble
        requantized[4 + 16 + 7] = 0x00; // run 2, byte 7, high nibble
        requantized[4 + 24 + 3] = 0x07; // run 3, byte 3, high nibble
        assert_eq!(quantize_nvfp4(&expected), requantized);
        assert_eq!(quantize(WeightFormat::Nvfp4, &expected), requantized);
    }

    #[test]
    fn nvfp4_all_zero_block() {
        // amax / 6 = 0 encodes as scale 0, and zero is code 0.
        let bytes = quantize_nvfp4(&[0.0; 64]);
        assert_eq!(bytes, [0u8; 36]);
        assert!(dequantize_nvfp4(&bytes).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn ue4m3_decodes_at_its_edges() {
        // ggml_ue4m3_to_fp32: exp = (x >> 3) & 0xF, man = x & 7, value
        // man * 2^-9 when exp is 0 and (1 + man / 8) * 2^(exp - 7)
        // otherwise, and the result is half of that.
        let cases: [(u8, f32); 18] = [
            (0x00, 0.0),
            (0x01, 0.000_976_562_5), // 1 * 2^-9 / 2, the smallest
            (0x07, 0.006_835_937_5), // 7 * 2^-9 / 2, the largest subnormal
            (0x08, 0.007_812_5),     // 2^-6 / 2, the smallest normal
            (0x0F, 0.014_648_437_5), // 1.875 * 2^-6 / 2
            (0x38, 0.5),             // exponent 7 is 2^0
            (0x39, 0.5625),          // 1.125 / 2
            (0x3F, 0.9375),          // 1.875 / 2
            (0x40, 1.0),             // 2^1 / 2
            (0x77, 120.0),           // 1.875 * 2^7 / 2
            (0x78, 128.0),           // 2^8 / 2
            (0x7E, 224.0),           // 1.75 * 2^8 / 2, the largest
            (0x7F, 0.0),             // NaN in E4M3, decoded as zero
            (0x80, 0.0),             // sign bit set, subnormal with man 0
            (0x81, 0.000_976_562_5), // sign bit ignored: as 0x01
            (0xB8, 0.5),             // as 0x38
            (0xFE, 224.0),           // as 0x7E
            (0xFF, 240.0),           // not 0x7F, so 1.875 * 2^8 / 2
        ];
        for (byte, value) in cases {
            assert_eq!(ue4m3_to_f32(byte), value, "{byte:#04x}");
        }
        assert_eq!(ue4m3_to_f32(0x01), pow2(-10));
        assert_eq!(ue4m3_to_f32(0x08), pow2(-7));
        // Subnormals run into normals without a gap or a step back, and
        // every byte up to the largest is above the one before.
        for byte in 1..=0x7Eu8 {
            assert!(ue4m3_to_f32(byte) > ue4m3_to_f32(byte - 1), "{byte:#04x}");
        }
        // The sign bit changes nothing below 0x7F.
        for byte in 0..0x7Fu8 {
            assert_eq!(ue4m3_to_f32(byte | 0x80), ue4m3_to_f32(byte));
        }
    }

    #[test]
    fn ue4m3_encodes_at_its_edges() {
        let below = |x: f32| f32::from_bits(x.to_bits() - 1);
        // `!(x > 0.0f)` returns 0.
        assert_eq!(f32_to_ue4m3(0.0), 0);
        assert_eq!(f32_to_ue4m3(-0.0), 0);
        assert_eq!(f32_to_ue4m3(-1.0), 0);
        assert_eq!(f32_to_ue4m3(f32::NAN), 0);
        assert_eq!(f32_to_ue4m3(f32::from_bits(1)), 0);

        // Below 2^-6 the code is (int)(x * 512 + 0.5), at most 7.
        assert_eq!(f32_to_ue4m3(0.0009), 0x00); // 0.4608 + 0.5 < 1
        assert_eq!(f32_to_ue4m3(pow2(-10)), 0x01); // 0.5 + 0.5 = 1
        assert_eq!(f32_to_ue4m3(pow2(-9)), 0x01);
        assert_eq!(f32_to_ue4m3(1.49 / 512.0), 0x01);
        assert_eq!(f32_to_ue4m3(1.5 / 512.0), 0x02); // 1.5 + 0.5 = 2
        assert_eq!(f32_to_ue4m3(7.0 / 512.0), 0x07);
        // 7.9 / 512 wants 8, which would be the first normal; it stays 7.
        assert_eq!(f32_to_ue4m3(7.9 / 512.0), 0x07);
        assert_eq!(f32_to_ue4m3(below(pow2(-6))), 0x07);
        assert_eq!(f32_to_ue4m3(pow2(-6)), 0x08);

        // From 2^-6 the three bits after the leading one are kept and the
        // next bit is added to them: halves round up.
        assert_eq!(f32_to_ue4m3(1.0), 0x38);
        assert_eq!(f32_to_ue4m3(below(1.0625)), 0x38);
        // 1.0625 is halfway between 1.0 (0x38) and 1.125 (0x39). Ties to
        // even would give 0x38.
        assert_eq!(f32_to_ue4m3(1.0625), 0x39);
        assert_eq!(f32_to_ue4m3(1.125), 0x39);
        assert_eq!(f32_to_ue4m3(1.5), 0x3C);
        assert_eq!(f32_to_ue4m3(1.875), 0x3F);
        // 1.9375 rounds its mantissa up to 8, which carries: 2.0.
        assert_eq!(f32_to_ue4m3(1.9375), 0x40);
        assert_eq!(f32_to_ue4m3(2.0), 0x40);

        // The top. 240 is 1.875 * 2^7, exponent field 14. Halfway to 256
        // the carry reaches exponent field 15, and every value there is
        // written as 0x7E, which is 448.
        assert_eq!(f32_to_ue4m3(240.0), 0x77);
        assert_eq!(f32_to_ue4m3(below(248.0)), 0x77);
        assert_eq!(f32_to_ue4m3(248.0), 0x7E);
        assert_eq!(f32_to_ue4m3(256.0), 0x7E);
        assert_eq!(f32_to_ue4m3(300.0), 0x7E);
        assert_eq!(f32_to_ue4m3(448.0), 0x7E);
        assert_eq!(f32_to_ue4m3(449.0), 0x7E);
        assert_eq!(f32_to_ue4m3(1e9), 0x7E);
        assert_eq!(f32_to_ue4m3(f32::INFINITY), 0x7E);

        // Every scale below exponent field 15 encodes back to its own
        // byte. The decoder gives half the value, hence the 2.
        for byte in 0..0x78u8 {
            assert_eq!(f32_to_ue4m3(2.0 * ue4m3_to_f32(byte)), byte);
        }
        for byte in 0x78..=0x7Eu8 {
            assert_eq!(f32_to_ue4m3(2.0 * ue4m3_to_f32(byte)), 0x7E);
        }
    }

    #[test]
    fn nvfp4_tiny_runs_decode_to_zero() {
        let mut values = [0.0f32; 64];
        // Run 0: 6 * 2^-10 is the smallest magnitude with a scale. A sixth
        // of it is 2^-10, which encodes as 0x01 and decodes to a half scale
        // of 2^-10, so the value is code 5 (6) and comes back exactly.
        values[0] = 6.0 * pow2(-10);
        values[8] = -3.0 * pow2(-10);
        // Run 1: 0.005 / 6 * 512 + 0.5 is 0.93, below 1: scale 0, and the
        // whole run is lost.
        values[16] = 0.005;
        values[17] = -0.004;
        // Run 2 is zeros.
        // Run 3: 0.09 / 6 = 0.015 is just under 2^-6, so it is a subnormal
        // scale: (int)(7.68 + 0.5) = 8, held at 7. The half scale is
        // 7 * 2^-10 and the largest code gives 84 * 2^-10 = 0.082, short
        // of 0.09.
        values[48] = 0.09;
        let bytes = quantize_nvfp4(&values);
        assert_eq!(&bytes[..4], &[0x01, 0x00, 0x00, 0x07]);
        // Run 0: code 5 low and code 11 (-3) high in its first byte.
        assert_eq!(bytes[4], 0xB5);
        assert!(bytes[4 + 8..4 + 24].iter().all(|&q| q == 0));
        assert_eq!(bytes[4 + 24], 0x07);

        let back = dequantize_nvfp4(&bytes);
        assert_eq!(back[0], values[0]);
        assert_eq!(back[8], values[8]);
        assert!(back[16..48].iter().all(|&v| v == 0.0));
        assert_eq!(back[48], 84.0 * pow2(-10));
    }

    #[test]
    fn nvfp4_large_runs_saturate() {
        let mut values = [0.0f32; 64];
        // Run 0: 1536 / 6 = 256 has exponent field 15 and is written as
        // 0x7E, half scale 224. The levels near 1536 are 6 * 224 = 1344
        // and 8 * 224 = 1792; 1344 is nearer.
        values[0] = 1536.0;
        // Run 1: far above the largest scale. Everything clamps to
        // 12 * 224 = 2688.
        values[16] = 1e6;
        values[17] = -1e6;
        values[18] = 2688.0;
        // Run 2: 1488 / 6 = 248 rounds up into exponent field 15 as well.
        values[32] = 1488.0;
        // Run 3: 1440 / 6 = 240 is the largest scale that is kept as it
        // is, 0x77, half scale 120, and 1440 is 12 * 120.
        values[48] = 1440.0;
        let bytes = quantize_nvfp4(&values);
        assert_eq!(&bytes[..4], &[0x7E, 0x7E, 0x7E, 0x77]);
        assert_eq!(bytes[4], 0x05);
        assert_eq!(&bytes[4 + 8..4 + 8 + 3], &[0x07, 0x0F, 0x07]);
        assert_eq!(bytes[4 + 16], 0x05);
        assert_eq!(bytes[4 + 24], 0x07);

        let back = dequantize_nvfp4(&bytes);
        assert_eq!(back[0], 1344.0);
        assert_eq!(&back[16..19], &[2688.0, -2688.0, 2688.0]);
        assert_eq!(back[32], 1344.0);
        assert_eq!(back[48], 1440.0);
    }

    #[test]
    fn nvfp4_round_trip_stays_within_the_error_bound() {
        // One size for each run of 16. A sixth of each is from 2^-6 up, so
        // the scale is a normal UE4M3 and rounds relative to its size, and
        // at most 448, so the largest code covers the run. Outside that
        // range the scale saturates; the two tests above cover it.
        let sizes = [0.1, 0.37, 1.0, 5.0, 77.0, 1000.0, 1535.0, 1600.0, 2600.0f32];
        let mut values = noise(41, 64 * 36);
        for (i, run) in values.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let size = sizes[i % sizes.len()];
            run.iter_mut().for_each(|v| *v *= size);
            // Noise alone could leave a run without a value near its size.
            run[i % 16] = if i % 2 == 0 { size } else { -size };
        }
        let bytes = quantize_nvfp4(&values);
        assert_eq!(bytes.len(), 36 * NVFP4_BLOCK_BYTES);
        let back = dequantize_nvfp4(&bytes);
        assert_eq!(back.len(), values.len());

        let mut clamped = 0;
        let blocks = values.as_chunks::<64>().0.iter();
        let blocks = blocks.zip(back.as_chunks::<64>().0);
        for ((original, restored), raw) in blocks.zip(bytes.as_chunks::<NVFP4_BLOCK_BYTES>().0) {
            let runs = original.as_chunks::<16>().0.iter();
            let runs = runs.zip(restored.as_chunks::<16>().0);
            for (s, (original, restored)) in runs.enumerate() {
                let d = ue4m3_to_f32(raw[s]);
                let amax = original.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                // The scale is amax / 6 rounded to four significant bits,
                // or 448 where that is larger. Twelve half scales are six
                // scales.
                assert!(d > 0.0);
                assert!(12.0 * d >= amax * (15.0 / 16.0));
                assert!(12.0 * d <= (amax * (17.0 / 16.0)).max(2688.0));
                for (&a, &b) in original.iter().zip(restored) {
                    assert_e2m1_error(a, b, d);
                    // A scale that rounded down leaves the largest values
                    // above the top code, by less than the last step.
                    assert!((a - b).abs() <= 2.0 * d);
                    if a.abs() > 12.0 * d {
                        clamped += 1;
                    }
                }
                assert!(restored.iter().any(|&v| v != 0.0));
            }
            // Zero is never written as code 8.
            assert!(raw[4..].iter().all(|&q| q & 0x0f != 8 && q >> 4 != 8));
        }
        assert!(clamped > 0);
    }

    #[test]
    fn generic_matvec_matches_a_plain_loop_for_every_format() {
        let (rows, cols) = (3, 128);
        for (i, format) in WeightFormat::ALL.into_iter().enumerate() {
            let name = format.name();
            let weights = quantize(format, &noise(50 + i as u64, rows * cols));
            assert_eq!(weights.len(), format.bytes(rows, cols), "{name}");
            let input = noise(60 + i as u64, cols);
            let (output, magnitudes) = matvec(format, &weights, rows, cols, &input);
            assert_eq!((output.len(), magnitudes.len()), (rows, rows), "{name}");

            let dense = dequantize(format, &weights);
            assert_eq!(dense.len(), rows * cols, "{name}");
            let results = output.iter().zip(&magnitudes);
            for (r, (&got, &got_magnitude)) in results.enumerate() {
                let mut sum = 0.0f32;
                let mut magnitude = 0.0f32;
                for c in 0..cols {
                    sum += dense[r * cols + c] * input[c];
                    magnitude += (dense[r * cols + c] * input[c]).abs();
                }
                // The f32 loop is the one that drifts; allow it its
                // rounding.
                let tolerance = magnitude * cols as f32 * f32::EPSILON;
                assert!(
                    (got - sum).abs() <= tolerance,
                    "{name} row {r}: {got} vs {sum}"
                );
                assert!(
                    (got_magnitude - magnitude).abs() <= tolerance,
                    "{name} row {r}: magnitude {got_magnitude} vs {magnitude}"
                );
                assert!(got != 0.0 && got_magnitude > got.abs(), "{name}");
            }
        }
    }

    #[test]
    fn generic_matvec_on_hand_written_rows_of_each_new_format() {
        // Q2_0, two rows of one block, d = 0.5 and d = 2.0 (half 0x4000).
        // Code 1 everywhere (0x55) is zero. Row 0 has code 3 (1.0) at
        // column 0 and code 0 (-0.5) at column 63; row 1 has code 2 (2.0)
        // at column 5 (byte 1, bits 2..4: 01 01 10 01 = 0x59).
        let mut weights = [0x55u8; 36];
        weights[0..2].copy_from_slice(&[0x00, 0x38]);
        weights[2] = 0x57;
        weights[17] = 0x15;
        weights[18..20].copy_from_slice(&[0x00, 0x40]);
        weights[21] = 0x59;
        let mut input = [100.0f32; 64];
        input[0] = 3.0;
        input[63] = 4.0;
        input[5] = -1.5;
        // Row 0: 1.0 * 3.0 + -0.5 * 4.0 = 1.0, of magnitude 5.0.
        // Row 1: 2.0 * -1.5 = -3.0.
        let (output, magnitudes) = matvec(WeightFormat::Q2_0, &weights, 2, 64, &input);
        assert_eq!(output, [1.0, -3.0]);
        assert_eq!(magnitudes, [5.0, 3.0]);

        // MXFP4, one row of two blocks, half scales 0.5 (e = 127) and 2.0
        // (e = 129). Block 0 has code 7 (6.0) at column 1 and code 9
        // (-0.5) at column 16; block 1 has code 13 (-6 * 2 = -12.0) at
        // column 32 + 31.
        let mut weights = [0u8; 34];
        weights[0] = 127;
        weights[1] = 0x90;
        weights[2] = 0x07;
        weights[17] = 129;
        weights[33] = 0xD0;
        let mut input = [100.0f32; 64];
        input[1] = 0.5;
        input[16] = 2.0;
        input[63] = 0.25;
        // 6.0 * 0.5 + -0.5 * 2.0 + -12.0 * 0.25 = -1.0, of magnitude 7.0.
        let (output, magnitudes) = matvec(WeightFormat::Mxfp4, &weights, 1, 64, &input);
        assert_eq!(output, [-1.0]);
        assert_eq!(magnitudes, [7.0]);

        // NVFP4, one row of one block. Run 1 has half scale 1.0 (0x40) and
        // code 2 (2.0) at its value 9, column 25: the high nibble of its
        // byte 1. Run 3 has half scale 0.75 (0x3C) and code 15 (-9.0) at
        // its value 7, column 55: the low nibble of its byte 7. The other
        // runs have scale 0, so their codes, all 7, count for nothing.
        let mut weights = [0x77u8; 36];
        weights[0..4].copy_from_slice(&[0x00, 0x40, 0x00, 0x3C]);
        weights[4 + 8..4 + 16].fill(0);
        weights[4 + 24..4 + 32].fill(0);
        weights[4 + 8 + 1] = 0x20;
        weights[4 + 24 + 7] = 0x0F;
        let mut input = [100.0f32; 64];
        input[25] = 1.5;
        input[55] = -2.0;
        // 2.0 * 1.5 + -9.0 * -2.0 = 21.0.
        let (output, magnitudes) = matvec(WeightFormat::Nvfp4, &weights, 1, 64, &input);
        assert_eq!(output, [21.0]);
        assert_eq!(magnitudes, [21.0]);
    }

    #[test]
    #[should_panic(expected = "multiple of 64")]
    fn q2_0_quantize_rejects_a_partial_block() {
        quantize_q2_0(&[0.0; 32]);
    }

    #[test]
    #[should_panic(expected = "18-byte blocks")]
    fn q2_0_dequantize_rejects_a_partial_block() {
        dequantize_q2_0(&[0; 19]);
    }

    #[test]
    #[should_panic(expected = "multiple of 32")]
    fn mxfp4_quantize_rejects_a_partial_block() {
        quantize_mxfp4(&[0.0; 48]);
    }

    #[test]
    #[should_panic(expected = "17-byte blocks")]
    fn mxfp4_dequantize_rejects_a_partial_block() {
        dequantize_mxfp4(&[0; 18]);
    }

    #[test]
    #[should_panic(expected = "multiple of 64")]
    fn nvfp4_quantize_rejects_a_partial_block() {
        quantize_nvfp4(&[0.0; 32]);
    }

    #[test]
    #[should_panic(expected = "36-byte blocks")]
    fn nvfp4_dequantize_rejects_a_partial_block() {
        dequantize_nvfp4(&[0; 32]);
    }
}
