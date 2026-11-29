//! The unquantized types: F32, F16 and BF16. A "block" is one value.

/// Widens an IEEE 754 half float, given as its bits, to f32. Every half is
/// exactly representable as an f32, so this never rounds.
///
/// ggml reads every half scale with `GGML_FP16_TO_FP32`, which on the
/// reference machine is the processor's own conversion. This gives the same
/// bits for all 65536 halves: like the processor, it quiets a signalling
/// NaN (sets the top mantissa bit) and keeps the rest of its payload.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let magnitude = match exponent {
        // Zero and subnormals: mantissa * 2^-24, exact in f32.
        0 => (mantissa as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        // Infinity, and NaN with its payload, made quiet.
        0x1f if mantissa == 0 => 0x7f80_0000,
        0x1f => 0x7fc0_0000 | (mantissa << 13),
        // Normal: rebias the exponent from 15 to 127.
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// The half at the start of `bytes`, widened.
pub(super) fn half(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Widens a bfloat16, given as its bits: they are the top half of the f32
/// (`ggml_compute_bf16_to_fp32` in `ggml-impl.h`). Exact.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// F32: four little-endian bytes are the value. ggml has no `to_float` for
/// it; the bytes are the tensor.
pub(super) fn f32_block(block: &[u8; 4], out: &mut [f32; 1]) {
    out[0] = f32::from_le_bytes(*block);
}

/// F16: `ggml_fp16_to_fp32_row`.
pub(super) fn f16_block(block: &[u8; 2], out: &mut [f32; 1]) {
    out[0] = f16_to_f32(u16::from_le_bytes(*block));
}

/// BF16: `ggml_bf16_to_fp32_row`.
pub(super) fn bf16_block(block: &[u8; 2], out: &mut [f32; 1]) {
    out[0] = bf16_to_f32(u16::from_le_bytes(*block));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        // The smallest subnormal and the smallest normal.
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14));
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert_eq!(f16_to_f32(0x7e00).to_bits(), 0x7fc0_0000);
        // A signalling NaN comes out quiet, payload kept.
        assert_eq!(f16_to_f32(0xfc01).to_bits(), 0xffc0_2000);
    }

    #[test]
    fn bf16_is_the_top_half_of_an_f32() {
        for value in [0.0f32, -0.0, 1.0, -1.5, 3.0e-5, 1.0e30] {
            let top = (value.to_bits() >> 16) as u16;
            assert_eq!(bf16_to_f32(top).to_bits(), value.to_bits() & 0xffff_0000);
        }
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc020), -2.5);
    }
}
