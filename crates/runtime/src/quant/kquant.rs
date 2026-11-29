//! The K-quants: Q4_K, Q5_K and Q6_K, 256 values to a block. Ports of
//! `dequantize_row_q4_K`, `dequantize_row_q5_K` and `dequantize_row_q6_K`
//! in `ggml/src/ggml-quants.c`.

use super::float::half;

/// How Q4_K and Q5_K turn a code into a weight: `scale * code - min`.
///
/// The reference build may contract this expression into a fused
/// multiply-subtract (clang for arm64 does by default), which rounds once
/// where this rounds twice. It makes no difference: `scale` is a half (11
/// significant bits) times a 6-bit integer and `code` has at most 5 bits,
/// so the product has at most 22 significant bits and is exact in f32
/// either way. Only the subtraction rounds.
fn weight(scale: f32, code: u8, min: f32) -> f32 {
    scale * f32::from(code) - min
}

/// The 6-bit scale and 6-bit min of sub-block `j` (0 to 7), from the twelve
/// bytes Q4_K and Q5_K pack them into (`get_scale_min_k4`). The first four
/// sub-blocks have theirs in the low six bits of bytes `j` and `j + 4`; the
/// last four have the low four bits of each in byte `j + 4` and the high
/// two in the top bits of bytes `j - 4` and `j`.
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    let (scale, min) = if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    };
    (f32::from(scale), f32::from(min))
}

/// Q4_K, 144 bytes to 256 values: half `d`, half `dmin`, twelve bytes of
/// 6-bit scales and mins, then 128 bytes of 4-bit codes.
///
/// The block is four runs of 64 values, each from 32 bytes of codes: the
/// low nibbles are the first 32 values and the high nibbles the next 32,
/// each half with its own scale and min. A value is
/// `d * scale * code - dmin * min` (the file stores the negated minimum).
pub(super) fn q4_k_block(block: &[u8; 144], out: &mut [f32; 256]) {
    let d = half(&block[0..]);
    let min = half(&block[2..]);
    let scales = &block[4..16];
    let qs = &block[16..];
    for k in 0..4 {
        let (sc1, m1) = scale_min_k4(2 * k, scales);
        let (sc2, m2) = scale_min_k4(2 * k + 1, scales);
        let (d1, m1) = (d * sc1, min * m1);
        let (d2, m2) = (d * sc2, min * m2);
        let q = &qs[32 * k..32 * k + 32];
        let y = &mut out[64 * k..64 * k + 64];
        for l in 0..32 {
            y[l] = weight(d1, q[l] & 0x0f, m1);
            y[l + 32] = weight(d2, q[l] >> 4, m2);
        }
    }
}

/// Q5_K, 176 bytes to 256 values: half `d`, half `dmin`, twelve bytes of
/// scales and mins as in Q4_K, 32 bytes `qh` of high bits, then 128 bytes
/// of low nibbles laid out as Q4_K's codes are.
///
/// `qh` is not stepped through: byte `l` holds the fifth bit of value `l`
/// of each of the eight sub-blocks, sub-block `s` at bit `s`.
pub(super) fn q5_k_block(block: &[u8; 176], out: &mut [f32; 256]) {
    let d = half(&block[0..]);
    let min = half(&block[2..]);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..];
    for k in 0..4 {
        let (sc1, m1) = scale_min_k4(2 * k, scales);
        let (sc2, m2) = scale_min_k4(2 * k + 1, scales);
        let (d1, m1) = (d * sc1, min * m1);
        let (d2, m2) = (d * sc2, min * m2);
        let ql = &qs[32 * k..32 * k + 32];
        let y = &mut out[64 * k..64 * k + 64];
        for l in 0..32 {
            let high1 = ((qh[l] >> (2 * k)) & 1) << 4;
            let high2 = ((qh[l] >> (2 * k + 1)) & 1) << 4;
            y[l] = weight(d1, (ql[l] & 0x0f) + high1, m1);
            y[l + 32] = weight(d2, (ql[l] >> 4) + high2, m2);
        }
    }
}

/// Q6_K, 210 bytes to 256 values: 128 bytes `ql` of low nibbles, 64 bytes
/// `qh` of high bit pairs, sixteen signed 8-bit scales, and the half `d`
/// last.
///
/// The block is two halves of 128 values. In a half, byte `l` of `qh`
/// (0 to 31) carries the high two bits of values `l`, `l + 32`, `l + 64`
/// and `l + 96`, whose low nibbles are the low nibbles of `ql[l]` and
/// `ql[l + 32]` and then their high nibbles. Sixteen values share a scale.
/// A value is `d * scale * (code - 32)`, multiplied in that order.
pub(super) fn q6_k_block(block: &[u8; 210], out: &mut [f32; 256]) {
    let d = half(&block[208..]);
    for n in 0..2 {
        let ql = &block[64 * n..64 * n + 64];
        let qh = &block[128 + 32 * n..128 + 32 * n + 32];
        let sc = &block[192 + 8 * n..192 + 8 * n + 8];
        let y = &mut out[128 * n..128 * n + 128];
        let scale = |i: usize| d * f32::from(sc[i] as i8);
        let code = |low: u8, high: u8| f32::from((low | ((high & 3) << 4)) as i8 - 32);
        for l in 0..32 {
            let is = l / 16;
            y[l] = scale(is) * code(ql[l] & 0x0f, qh[l]);
            y[l + 32] = scale(is + 2) * code(ql[l + 32] & 0x0f, qh[l] >> 2);
            y[l + 64] = scale(is + 4) * code(ql[l] >> 4, qh[l] >> 4);
            y[l + 96] = scale(is + 6) * code(ql[l + 32] >> 4, qh[l] >> 6);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: [u8; 2] = 0x3c00u16.to_le_bytes();

    #[test]
    fn packed_scales_and_mins() {
        // Sub-block 1: scale 5, min 7. Sub-block 6: scale 0x2a, min 0x15.
        let mut q = [0u8; 12];
        q[1] = 5;
        q[5] = 7;
        q[10] = (0x5 << 4) | 0xa; // low nibbles of min and scale
        q[2] = 0b10 << 6; // high two bits of the scale
        q[6] = 0b01 << 6; // high two bits of the min
        assert_eq!(scale_min_k4(1, &q), (5.0, 7.0));
        assert_eq!(scale_min_k4(6, &q), (42.0, 21.0));
        // The top bits do not leak into sub-blocks 2 and 6's own low parts.
        assert_eq!(scale_min_k4(2, &q), (0.0, 0.0));
    }

    #[test]
    fn q4_k_by_hand() {
        let mut block = [0u8; 144];
        block[0..2].copy_from_slice(&ONE);
        block[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin 0.5
        block[4] = 3; // scale of sub-block 0
        block[8] = 4; // min of sub-block 0
        block[5] = 2; // scale of sub-block 1
        block[16] = 0xa5; // value 0: code 5, value 32: code 10
        let mut out = [0.0; 256];
        q4_k_block(&block, &mut out);
        assert_eq!(out[0], 3.0 * 5.0 - 2.0);
        assert_eq!(out[1], -2.0);
        assert_eq!(out[32], 20.0);
        assert_eq!(out[64], 0.0);
    }

    #[test]
    fn q5_k_by_hand() {
        let mut block = [0u8; 176];
        block[0..2].copy_from_slice(&ONE);
        block[4] = 1; // scale of sub-block 0
        block[5] = 1; // scale of sub-block 1
        block[4 + 3] = 2; // scale of sub-block 3
        block[16 + 7] = 0b0000_1010; // value 7: high bit in sub-blocks 1 and 3
        block[48 + 7] = 0x93; // sub-blocks 0 and 1, value 7: codes 3 and 9
        block[48 + 32 + 7] = 0x40; // sub-blocks 2 and 3, value 7: codes 0 and 4
        let mut out = [0.0; 256];
        q5_k_block(&block, &mut out);
        assert_eq!(out[7], 3.0);
        assert_eq!(out[32 + 7], 25.0);
        assert_eq!(out[64 + 7], 0.0);
        assert_eq!(out[96 + 7], 40.0);
    }

    #[test]
    fn q6_k_by_hand() {
        let mut block = [0u8; 210];
        block[208..].copy_from_slice(&ONE);
        for scale in &mut block[192..208] {
            *scale = 1;
        }
        block[192 + 2] = 0xfe; // sub-block 2 (values 32..48): scale -2
        block[192 + 8 + 7] = 3; // sub-block 15 (values 240..256): scale 3
        block[0] = 0x21; // value 0 low nibble 1, value 64 low nibble 2
        block[32] = 0x43; // value 32 low nibble 3, value 96 low nibble 4
        block[128] = 0b11_10_01_00; // high bits: 0, 1, 2, 3
        // Second half, l = 31: value 128 + 127 comes from ql[63] >> 4 and
        // qh[31] >> 6.
        block[64 + 63] = 0xf0;
        block[128 + 32 + 31] = 0b11 << 6;
        let mut out = [0.0; 256];
        q6_k_block(&block, &mut out);
        assert_eq!(out[0], 1.0 - 32.0);
        assert_eq!(out[32], -2.0 * (16.0 + 3.0 - 32.0));
        assert_eq!(out[64], 32.0 + 2.0 - 32.0);
        assert_eq!(out[96], 48.0 + 4.0 - 32.0);
        assert_eq!(out[1], -32.0);
        assert_eq!(out[255], 3.0 * 31.0);
    }
}
