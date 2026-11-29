//! The formats with one scale to a block and nothing else: Q4_0, Q8_0 and
//! Q2_0. Ports of `dequantize_row_q4_0`, `dequantize_row_q8_0` and
//! `dequantize_row_q2_0` in `ggml/src/ggml-quants.c`.

use super::float::half;

/// Q4_0, 18 bytes to 32 values: a half scale `d`, then sixteen bytes of
/// two 4-bit codes. In byte `j` the low nibble is value `j` and the high
/// nibble is value `j + 16`. A value is `(code - 8) * d`.
pub(super) fn q4_0_block(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = half(block);
    let qs = &block[2..];
    for j in 0..16 {
        out[j] = (i32::from(qs[j] & 0x0f) - 8) as f32 * d;
        out[j + 16] = (i32::from(qs[j] >> 4) - 8) as f32 * d;
    }
}

/// Q8_0, 34 bytes to 32 values: a half scale `d`, then 32 signed bytes. A
/// value is `code * d`.
pub(super) fn q8_0_block(block: &[u8; 34], out: &mut [f32; 32]) {
    let d = half(block);
    for (value, &q) in out.iter_mut().zip(&block[2..]) {
        *value = f32::from(q as i8) * d;
    }
}

/// Q2_0, 18 bytes to 64 values: a half scale `d`, then sixteen bytes of
/// four 2-bit codes, the first value of a byte in its two lowest bits. A
/// value is `(code - 1) * d`, so the codes stand for -1, 0, 1 and 2.
pub(super) fn q2_0_block(block: &[u8; 18], out: &mut [f32; 64]) {
    let d = half(block);
    let qs = &block[2..];
    for (j, value) in out.iter_mut().enumerate() {
        let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        *value = (i32::from(q) - 1) as f32 * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_by_hand() {
        let mut block = [0u8; 18];
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        block[2] = 0xf0; // value 0: code 0 -> -8, value 16: code 15 -> 7
        block[17] = 0x89; // value 15: code 9 -> 1, value 31: code 8 -> 0
        let mut out = [0.0; 32];
        q4_0_block(&block, &mut out);
        assert_eq!(out[0], -4.0);
        assert_eq!(out[16], 3.5);
        assert_eq!(out[15], 0.5);
        assert_eq!(out[31], 0.0);
        assert_eq!(out[1], -4.0);
    }

    #[test]
    fn q8_0_by_hand() {
        let mut block = [0u8; 34];
        block[..2].copy_from_slice(&0xb400u16.to_le_bytes()); // -0.25
        block[2] = 0x80; // -128
        block[3] = 0x7f; // 127
        block[33] = 0xff; // -1
        let mut out = [0.0; 32];
        q8_0_block(&block, &mut out);
        assert_eq!(out[0], 32.0);
        assert_eq!(out[1], -31.75);
        assert_eq!(out[31], 0.25);
        // Code 0 under a negative scale is negative zero, as in C.
        assert_eq!(out[2].to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn q2_0_by_hand() {
        let mut block = [0u8; 18];
        block[..2].copy_from_slice(&0x4000u16.to_le_bytes()); // 2.0
        block[2] = 0b11_10_01_00;
        let mut out = [0.0; 64];
        q2_0_block(&block, &mut out);
        assert_eq!(&out[..5], &[-2.0, 0.0, 2.0, 4.0, -2.0]);
    }
}
