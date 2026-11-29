//! The codebook formats: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ1_S and
//! IQ4_XS, 256 values to a block. Ports of the `dequantize_row_iq*`
//! functions in `ggml/src/ggml-quants.c`.
//!
//! The 2- and 3-bit formats store, for each group of eight (or four)
//! values, an index into a grid of magnitudes and a set of sign bits; a
//! group of 32 values shares a 4-bit scale. Everything is multiplied in the
//! order the C multiplies it, so the results are ggml's bit for bit.

use super::float::half;
use super::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

/// `IQ1S_DELTA` in `ggml-common.h`.
const IQ1S_DELTA: f32 = 0.125;

fn u16_at(bytes: &[u8], index: usize) -> u16 {
    u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]])
}

fn u32_at(bytes: &[u8], index: usize) -> u32 {
    let b = &bytes[4 * index..4 * index + 4];
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Eight values from one grid entry: `scale * magnitude * sign`, where
/// value `j`'s magnitude is byte `j` of the entry and it is negative when
/// bit `j` of `signs` is set (`kmask_iq2xs[j]` is `1 << j`).
fn signed_group(scale: f32, grid: u64, signs: u8, out: &mut [f32]) {
    for (j, value) in out.iter_mut().enumerate() {
        let magnitude = f32::from((grid >> (8 * j)) as u8);
        let sign = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
        *value = scale * magnitude * sign;
    }
}

/// IQ2_XXS, 66 bytes to 256 values: half `d`, then eight groups of eight
/// bytes, one for each 32 values.
///
/// The first four bytes of a group are grid indices, one for each eight
/// values. The last four are a little-endian `u32`: four 7-bit sign indices
/// from the bottom up, and the group's 4-bit scale in the top bits. The
/// scale of a group is `d * (0.5 + s) * 0.25`.
pub(super) fn iq2_xxs_block(block: &[u8; 66], out: &mut [f32; 256]) {
    let d = half(block);
    for ib32 in 0..8 {
        let group = &block[2 + 8 * ib32..10 + 8 * ib32];
        let aux = u32_at(group, 1);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[usize::from(group[l])];
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let at = 32 * ib32 + 8 * l;
            signed_group(db, grid, signs, &mut out[at..at + 8]);
        }
    }
}

/// IQ2_XS, 74 bytes to 256 values: half `d`, 32 little-endian `u16` (one
/// for each eight values: a 9-bit grid index below a 7-bit sign index),
/// then eight scale bytes, one for each 32 values.
///
/// A scale byte holds two 4-bit scales: the low nibble for the first
/// sixteen values of its 32, the high nibble for the last sixteen.
pub(super) fn iq2_xs_block(block: &[u8; 74], out: &mut [f32; 256]) {
    let d = half(block);
    let qs = &block[2..66];
    let scales = &block[66..];
    for (ib32, &scale) in scales.iter().enumerate() {
        let db = [
            d * (0.5 + f32::from(scale & 0x0f)) * 0.25,
            d * (0.5 + f32::from(scale >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let q = u16_at(qs, 4 * ib32 + l);
            let grid = IQ2XS_GRID[usize::from(q & 511)];
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
            let at = 32 * ib32 + 8 * l;
            signed_group(db[l / 2], grid, signs, &mut out[at..at + 8]);
        }
    }
}

/// IQ2_S, 82 bytes to 256 values: half `d`, 32 bytes of grid index low
/// bits, 32 sign bytes, eight bytes `qh` of grid index high bits, eight
/// scale bytes as in IQ2_XS.
///
/// The grid index of group-of-eight `l` (0 to 3) in group-of-32 `ib32` is
/// ten bits: its own byte, with bits `2l` and `2l + 1` of `qh[ib32]` above
/// it. The signs are plain bytes, bit `j` for value `j`; the sign table is
/// not used.
pub(super) fn iq2_s_block(block: &[u8; 82], out: &mut [f32; 256]) {
    let d = half(block);
    let qs = &block[2..34];
    let signs = &block[34..66];
    let qh = &block[66..74];
    let scales = &block[74..];
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + f32::from(scales[ib32] & 0x0f)) * 0.25,
            d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
        ];
        for l in 0..4 {
            // C: qs[l] | (qh[ib32] << (8-2*l) & 0x300), where the shift
            // binds tighter than the mask.
            let high = (usize::from(qh[ib32]) << (8 - 2 * l)) & 0x300;
            let grid = IQ2S_GRID[usize::from(qs[4 * ib32 + l]) | high];
            let at = 32 * ib32 + 8 * l;
            signed_group(db[l / 2], grid, signs[4 * ib32 + l], &mut out[at..at + 8]);
        }
    }
}

/// IQ3_XXS, 98 bytes to 256 values: half `d`, 64 grid index bytes (one for
/// each **four** values), then eight little-endian `u32`, one for each 32
/// values, laid out as IQ2_XXS's are: four 7-bit sign indices and a 4-bit
/// scale on top.
///
/// The scale of a group is `d * (0.5 + s) * 0.5`. A sign index covers eight
/// values, so two grid entries.
pub(super) fn iq3_xxs_block(block: &[u8; 98], out: &mut [f32; 256]) {
    let d = half(block);
    let qs = &block[2..66];
    let scales_and_signs = &block[66..];
    for ib32 in 0..8 {
        let aux = u32_at(scales_and_signs, ib32);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let low = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l])];
            let high = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l + 1])];
            let grid = u64::from(low) | (u64::from(high) << 32);
            let at = 32 * ib32 + 8 * l;
            signed_group(db, grid, signs, &mut out[at..at + 8]);
        }
    }
}

/// IQ1_S, 50 bytes to 256 values: half `d`, 32 bytes of grid index low
/// bits (one for each eight values), then eight little-endian `u16` `qh`,
/// one for each 32 values.
///
/// A `qh` holds, from the bottom, four 3-bit high parts of the grid
/// indices, a 3-bit scale `s` and one bit choosing the sign of the shift
/// `delta` (0.125, negative when the bit is set). A grid entry is eight
/// values in {-1, 0, 1}, and a weight is
/// `d * (2s + 1) * (grid value + delta)`: the sum first, then one product.
pub(super) fn iq1_s_block(block: &[u8; 50], out: &mut [f32; 256]) {
    let d = half(block);
    let qs = &block[2..34];
    let qh = &block[34..];
    for ib in 0..8 {
        let h = u16_at(qh, ib);
        let dl = d * f32::from(2 * ((h >> 12) & 7) + 1);
        let delta = if h & 0x8000 != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        for l in 0..4 {
            let index = usize::from(qs[4 * ib + l]) | (usize::from((h >> (3 * l)) & 7) << 8);
            let grid = IQ1S_GRID[index];
            for j in 0..8 {
                let value = f32::from((grid >> (8 * j)) as u8 as i8);
                out[32 * ib + 8 * l + j] = dl * (value + delta);
            }
        }
    }
}

/// IQ4_XS, 136 bytes to 256 values: half `d`, a `u16` `scales_h`, four
/// bytes `scales_l`, then 128 bytes of 4-bit codes.
///
/// Each 32 values share a 6-bit scale: four low bits from a nibble of
/// `scales_l` and two high bits from `scales_h`, minus 32. Their sixteen
/// bytes of codes hold the first sixteen values in the low nibbles and the
/// last sixteen in the high nibbles, and a code is an index into the
/// sixteen non-linear levels of `kvalues_iq4nl`.
pub(super) fn iq4_xs_block(block: &[u8; 136], out: &mut [f32; 256]) {
    let d = half(block);
    let scales_h = u16_at(block, 1);
    let scales_l = &block[4..8];
    let qs = &block[8..];
    for ib in 0..8 {
        let low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f;
        let high = ((scales_h >> (2 * ib)) & 3) as u8;
        let ls = i32::from(low | (high << 4));
        let dl = d * (ls - 32) as f32;
        let q = &qs[16 * ib..16 * ib + 16];
        let y = &mut out[32 * ib..32 * ib + 32];
        for j in 0..16 {
            y[j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] & 0x0f)]);
            y[j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: [u8; 2] = 0x3c00u16.to_le_bytes();

    #[test]
    fn iq2_xxs_by_hand() {
        let mut block = [0u8; 66];
        block[..2].copy_from_slice(&ONE);
        // Group 1 (values 32..64): grid indices 0, 1, 0, 0; sign index 1
        // for the second eight values; scale 3.
        block[2 + 8 + 1] = 1;
        let aux: u32 = (3 << 28) | (1 << 7);
        block[2 + 8 + 4..2 + 16].copy_from_slice(&aux.to_le_bytes());
        let mut out = [0.0; 256];
        iq2_xxs_block(&block, &mut out);
        // Every group has scale bits 0 except group 1.
        assert_eq!(out[0], 0.5 * 0.25 * 8.0);
        let db = 3.5 * 0.25;
        assert_eq!(out[32], db * 8.0);
        // iq2xxs_grid[1] = 0x080808080808082b and ksigns_iq2xs[1] = 0x81:
        // values 0 and 7 of the eight are negative.
        assert_eq!(out[40], -db * 43.0);
        assert_eq!(out[41], db * 8.0);
        assert_eq!(out[47], -db * 8.0);
    }

    #[test]
    fn iq2_xs_by_hand() {
        let mut block = [0u8; 74];
        block[..2].copy_from_slice(&ONE);
        // Group 2 (values 64..96): its third u16 has grid index 1 and sign
        // index 2; the scale byte gives 1 to the first half and 5 to the
        // second.
        let q: u16 = (2 << 9) | 1;
        block[2 + 2 * (4 * 2 + 2)..2 + 2 * (4 * 2 + 2) + 2].copy_from_slice(&q.to_le_bytes());
        block[66 + 2] = 0x51;
        let mut out = [0.0; 256];
        iq2_xs_block(&block, &mut out);
        assert_eq!(out[64], 1.5 * 0.25 * 8.0);
        let db = 5.5 * 0.25;
        // ksigns_iq2xs[2] = 0x82: values 1 and 7 are negative.
        assert_eq!(out[80], db * 43.0);
        assert_eq!(out[81], -db * 8.0);
        assert_eq!(out[87], -db * 8.0);
        assert_eq!(out[88], db * 8.0);
    }

    #[test]
    fn iq2_s_by_hand() {
        let mut block = [0u8; 82];
        block[..2].copy_from_slice(&ONE);
        // Group 0, third eight values: index 1 with high bits 0b00, signs
        // 0x05. Fourth eight values: index 0 with high bits 0b11.
        block[2 + 2] = 1;
        block[34 + 2] = 0x05;
        block[66] = 0b11 << 6;
        block[74] = 0x20; // scales: 0 for the first half, 2 for the second
        let mut out = [0.0; 256];
        iq2_s_block(&block, &mut out);
        let db = 2.5 * 0.25;
        assert_eq!(out[16], -db * 43.0);
        assert_eq!(out[17], db * 8.0);
        assert_eq!(out[18], -db * 8.0);
        let entry = IQ2S_GRID[0x300];
        assert_eq!(out[24], db * f32::from(entry as u8));
        assert_eq!(out[31], db * f32::from((entry >> 56) as u8));
    }

    #[test]
    fn iq3_xxs_by_hand() {
        let mut block = [0u8; 98];
        block[..2].copy_from_slice(&ONE);
        // Group 7, last eight values: grid entries 0 and 1, sign index 1,
        // scale 15.
        block[2 + 8 * 7 + 7] = 1;
        let aux: u32 = (15 << 28) | (1 << 21);
        block[66 + 28..].copy_from_slice(&aux.to_le_bytes());
        let mut out = [0.0; 256];
        iq3_xxs_block(&block, &mut out);
        assert_eq!(out[0], 0.5 * 0.5 * 4.0);
        let db = 15.5 * 0.5;
        // iq3xxs_grid[0] = 0x04040404, iq3xxs_grid[1] = 0x04040414.
        assert_eq!(out[248], -db * 4.0);
        assert_eq!(out[249], db * 4.0);
        assert_eq!(out[252], db * 20.0);
        assert_eq!(out[255], -db * 4.0);
    }

    #[test]
    fn iq1_s_by_hand() {
        let mut block = [0u8; 50];
        block[..2].copy_from_slice(&ONE);
        // Group 3: scale 2 (so 5), negative delta, and the second eight
        // values use grid index 1 | (0 << 8).
        block[2 + 4 * 3 + 1] = 1;
        let h: u16 = 0x8000 | (2 << 12);
        block[34 + 6..34 + 8].copy_from_slice(&h.to_le_bytes());
        let mut out = [0.0; 256];
        iq1_s_block(&block, &mut out);
        // iq1s_grid[0] is all -1; iq1s_grid[1] = 0xffffffffffffff01.
        assert_eq!(out[0], -1.0 + 0.125);
        assert_eq!(out[96], 5.0 * (-1.0 - 0.125));
        assert_eq!(out[104], 5.0 * (1.0 - 0.125));
        assert_eq!(out[105], 5.0 * (-1.0 - 0.125));
    }

    #[test]
    fn iq4_xs_by_hand() {
        let mut block = [0u8; 136];
        block[..2].copy_from_slice(&ONE);
        // Sub-block 5: low scale bits 0x3 in the high nibble of
        // scales_l[2], high bits 0b10 at bits 10 and 11 of scales_h: 35.
        block[2..4].copy_from_slice(&(0b10u16 << 10).to_le_bytes());
        block[4 + 2] = 0x30;
        block[8 + 16 * 5] = 0xf8; // value 0: code 8, value 16: code 15
        let mut out = [0.0; 256];
        iq4_xs_block(&block, &mut out);
        assert_eq!(out[0], -32.0 * -127.0);
        assert_eq!(out[160], 3.0);
        assert_eq!(out[176], 3.0 * 113.0);
        assert_eq!(out[161], 3.0 * -127.0);
    }
}
