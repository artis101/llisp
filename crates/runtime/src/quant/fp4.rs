//! The two formats whose codes are 4-bit E2M1 floats: MXFP4 and NVFP4.
//! Ports of `dequantize_row_mxfp4` and `dequantize_row_nvfp4` in
//! `ggml/src/ggml-quants.c` and of the scale decoders in `ggml-impl.h`.
//!
//! An E2M1 code is a sign bit, two exponent bits and one mantissa bit: 0,
//! 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives. ggml keeps the values
//! doubled ([`KVALUES_FP4`]) so the table is whole numbers and halves the
//! scale to make up for it; both scale decoders below return that half.

use super::tables::KVALUES_FP4;

/// Half of what an E8M0 scale byte stands for: `2^(x - 128)`. A port of
/// `ggml_e8m0_to_fp32_half`. Bytes 0 and 1 give subnormal f32s. Byte 255 is
/// NaN in the MX specification but decodes here, as in ggml, to `2^127`.
pub fn e8m0_to_f32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        (u32::from(x) - 1) << 23
    };
    f32::from_bits(bits)
}

/// Half of what a UE4M3 scale byte stands for: an unsigned float in the low
/// seven bits, four exponent bits with a bias of 7 and three mantissa bits,
/// subnormal when the exponent bits are zero. A port of
/// `ggml_ue4m3_to_fp32`, quirks included: bytes `0x00` and `0x7f` are zero,
/// and the top bit is ignored except that `0xff` misses the `0x7f` test and
/// decodes to 240.
pub fn ue4m3_to_f32_half(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = i32::from(x >> 3) & 0xf;
    let man = f32::from(x & 0x7);
    // ldexpf by these exponents is a multiplication by an exact power of
    // two, with no rounding anywhere in this range.
    let raw = if exp == 0 {
        man * exp2(-9)
    } else {
        (1.0 + man / 8.0) * exp2(exp - 7)
    };
    raw * 0.5
}

/// `2^n` for the exponents a UE4M3 scale uses, all normal f32s.
fn exp2(n: i32) -> f32 {
    debug_assert!((-9..=8).contains(&n));
    f32::from_bits(((n + 127) as u32) << 23)
}

fn code(nibble: u8, d: f32) -> f32 {
    f32::from(KVALUES_FP4[usize::from(nibble)]) * d
}

/// MXFP4, 17 bytes to 32 values: an E8M0 scale byte, then sixteen bytes of
/// two codes. In byte `j` the low nibble is value `j` and the high nibble
/// is value `j + 16`.
pub(super) fn mxfp4_block(block: &[u8; 17], out: &mut [f32; 32]) {
    let d = e8m0_to_f32_half(block[0]);
    let qs = &block[1..];
    for j in 0..16 {
        out[j] = code(qs[j] & 0x0f, d);
        out[j + 16] = code(qs[j] >> 4, d);
    }
}

/// NVFP4, 36 bytes to 64 values: four UE4M3 scale bytes, one for each run
/// of 16 values, then 32 bytes of two codes, eight bytes to a run. In byte
/// `j` of a run the low nibble is value `j` of the run and the high nibble
/// is value `j + 8`.
pub(super) fn nvfp4_block(block: &[u8; 36], out: &mut [f32; 64]) {
    for s in 0..4 {
        let d = ue4m3_to_f32_half(block[s]);
        let qs = &block[4 + 8 * s..12 + 8 * s];
        let run = &mut out[16 * s..16 * s + 16];
        for j in 0..8 {
            run[j] = code(qs[j] & 0x0f, d);
            run[j + 8] = code(qs[j] >> 4, d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e8m0_is_a_power_of_two() {
        assert_eq!(e8m0_to_f32_half(128), 1.0);
        assert_eq!(e8m0_to_f32_half(127), 0.5);
        assert_eq!(e8m0_to_f32_half(0), 0.25 * f32::MIN_POSITIVE);
        assert_eq!(e8m0_to_f32_half(1), 0.5 * f32::MIN_POSITIVE);
        assert_eq!(e8m0_to_f32_half(2), f32::MIN_POSITIVE);
        assert_eq!(e8m0_to_f32_half(255), 2f32.powi(127));
    }

    #[test]
    fn ue4m3_known_values() {
        assert_eq!(ue4m3_to_f32_half(0x00), 0.0);
        assert_eq!(ue4m3_to_f32_half(0x7f), 0.0);
        assert_eq!(ue4m3_to_f32_half(0x38), 0.5); // 1.0, halved
        assert_eq!(ue4m3_to_f32_half(0x3c), 0.75); // 1.5, halved
        assert_eq!(ue4m3_to_f32_half(0x01), 2f32.powi(-10));
        assert_eq!(ue4m3_to_f32_half(0x7e), 224.0); // 448, halved
        assert_eq!(ue4m3_to_f32_half(0xb8), 0.5); // the top bit is ignored
        assert_eq!(ue4m3_to_f32_half(0xff), 240.0);
    }

    #[test]
    fn nibbles_land_where_the_struct_says() {
        let mut block = [0u8; 17];
        block[0] = 128; // half scale 1: the values are the doubled table
        block[1] = 0x71; // value 0: code 1, value 16: code 7
        block[16] = 0x9f; // value 15: code 15, value 31: code 9
        let mut out = [0.0; 32];
        mxfp4_block(&block, &mut out);
        assert_eq!(
            (out[0], out[16], out[15], out[31]),
            (1.0, 12.0, -12.0, -1.0)
        );

        let mut block = [0u8; 36];
        block[..4].copy_from_slice(&[0x38, 0x40, 0x00, 0x38]);
        block[4] = 0x71; // run 0: value 0 and value 8
        block[12] = 0x02; // run 1: value 16
        block[20] = 0x77; // run 2 has a zero scale
        block[35] = 0xf0; // run 3: value 63
        let mut out = [0.0; 64];
        nvfp4_block(&block, &mut out);
        assert_eq!(
            (out[0], out[8], out[16], out[32], out[63]),
            (0.5, 6.0, 2.0, 0.0, -6.0)
        );
    }
}
