//! Weight formats, decoded on the CPU: every ggml tensor type the model's
//! two files hold, expanded to f32 exactly as ggml expands it.
//!
//! This is the reference path. It is written to be right, not fast: the
//! Metal kernels are checked against it, and it is itself checked against
//! ggml's own `to_float` (`ggml_get_type_traits(type)->to_float`, the
//! `dequantize_row_*` functions of `ggml/src/ggml-quants.c` at commit
//! `115deee`) on bytes read straight from the model files. The agreement is
//! bit for bit for every format, on every block compared.
//!
//! The model file (`inkling2_loop`) holds F32, BF16, Q8_0, Q4_K, Q5_K,
//! Q6_K, IQ4_XS, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, MXFP4, NVFP4 and
//! Q2_0; the projector holds F32 and Q8_0. F16 and Q4_0 are here for
//! completeness.
//!
//! # Layout
//!
//! A tensor's first dimension (`cols`) is a whole number of blocks, so a
//! row is `cols / block_values` blocks, rows follow one another with no
//! padding, and no block spans two rows. A 3-D expert tensor
//! `[cols, rows, experts]` is `experts` such matrices one after another:
//! expert `e` starts at byte `e * rows * row_bytes` ([`Format::expert`]).
//!
//! # Exactness
//!
//! Every decoder does the reference's f32 operations in the reference's
//! order. Nothing depends on whether the reference's compiler fused a
//! multiply into an add: most formats are products only, or a sum and then
//! a product, and in Q4_K and Q5_K, which do compute `scale * code - min`,
//! the product is exact (see `kquant`).
//!
//! A half scale that is NaN decodes to a NaN whose payload may differ from
//! the reference's; no file holds one.

mod float;
mod fp4;
mod iq;
mod kquant;
mod simple;
pub mod tables;

pub use float::{bf16_to_f32, f16_to_f32};
pub use fp4::{e8m0_to_f32_half, ue4m3_to_f32_half};

/// The most values any format puts in one block.
pub const MAX_BLOCK_VALUES: usize = 256;

/// A tensor type this runtime can decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q8_0,
    Q2_0,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq1S,
    Iq4Xs,
    Mxfp4,
    Nvfp4,
}

impl Format {
    pub const ALL: [Format; 17] = [
        Format::F32,
        Format::F16,
        Format::Bf16,
        Format::Q4_0,
        Format::Q8_0,
        Format::Q2_0,
        Format::Q4K,
        Format::Q5K,
        Format::Q6K,
        Format::Iq2Xxs,
        Format::Iq2Xs,
        Format::Iq2S,
        Format::Iq3Xxs,
        Format::Iq1S,
        Format::Iq4Xs,
        Format::Mxfp4,
        Format::Nvfp4,
    ];

    /// The format of ggml type number `number` (`enum ggml_type`, the
    /// number a GGUF file stores), if this module decodes it.
    pub fn from_ggml(number: u32) -> Option<Format> {
        Format::ALL
            .into_iter()
            .find(|format| format.ggml_type() == number)
    }

    /// The number of this type in `enum ggml_type`.
    pub fn ggml_type(self) -> u32 {
        match self {
            Format::F32 => 0,
            Format::F16 => 1,
            Format::Q4_0 => 2,
            Format::Q8_0 => 8,
            Format::Q4K => 12,
            Format::Q5K => 13,
            Format::Q6K => 14,
            Format::Iq2Xxs => 16,
            Format::Iq2Xs => 17,
            Format::Iq3Xxs => 18,
            Format::Iq1S => 19,
            Format::Iq2S => 22,
            Format::Iq4Xs => 23,
            Format::Bf16 => 30,
            Format::Mxfp4 => 39,
            Format::Nvfp4 => 40,
            Format::Q2_0 => 42,
        }
    }

    /// The name ggml prints for the type.
    pub fn name(self) -> &'static str {
        match self {
            Format::F32 => "f32",
            Format::F16 => "f16",
            Format::Bf16 => "bf16",
            Format::Q4_0 => "q4_0",
            Format::Q8_0 => "q8_0",
            Format::Q2_0 => "q2_0",
            Format::Q4K => "q4_K",
            Format::Q5K => "q5_K",
            Format::Q6K => "q6_K",
            Format::Iq2Xxs => "iq2_xxs",
            Format::Iq2Xs => "iq2_xs",
            Format::Iq2S => "iq2_s",
            Format::Iq3Xxs => "iq3_xxs",
            Format::Iq1S => "iq1_s",
            Format::Iq4Xs => "iq4_xs",
            Format::Mxfp4 => "mxfp4",
            Format::Nvfp4 => "nvfp4",
        }
    }

    /// Values in one block (`blck_size`). The unquantized types are a
    /// block of one value.
    pub fn block_values(self) -> usize {
        match self {
            Format::F32 | Format::F16 | Format::Bf16 => 1,
            Format::Q4_0 | Format::Q8_0 | Format::Mxfp4 => 32,
            Format::Q2_0 | Format::Nvfp4 => 64,
            Format::Q4K
            | Format::Q5K
            | Format::Q6K
            | Format::Iq2Xxs
            | Format::Iq2Xs
            | Format::Iq2S
            | Format::Iq3Xxs
            | Format::Iq1S
            | Format::Iq4Xs => 256,
        }
    }

    /// Bytes in one block (`type_size`, the size of the block struct).
    pub fn block_bytes(self) -> usize {
        match self {
            Format::F32 => 4,
            Format::F16 | Format::Bf16 => 2,
            Format::Q4_0 | Format::Q2_0 => 18,
            Format::Q8_0 => 34,
            Format::Q4K => 144,
            Format::Q5K => 176,
            Format::Q6K => 210,
            Format::Iq2Xxs => 66,
            Format::Iq2Xs => 74,
            Format::Iq2S => 82,
            Format::Iq3Xxs => 98,
            Format::Iq1S => 50,
            Format::Iq4Xs => 136,
            Format::Mxfp4 => 17,
            Format::Nvfp4 => 36,
        }
    }

    /// Bytes in a row of `cols` values: ggml's `nb[1]`.
    ///
    /// # Panics
    ///
    /// If `cols` is not a whole number of blocks.
    pub fn row_bytes(self, cols: usize) -> usize {
        assert!(
            cols.is_multiple_of(self.block_values()),
            "{} rows are whole blocks of {} values, got {cols} columns",
            self.name(),
            self.block_values()
        );
        cols / self.block_values() * self.block_bytes()
    }

    /// Bytes in one expert of `rows` rows of `cols` values: ggml's `nb[2]`.
    pub fn expert_bytes(self, cols: usize, rows: usize) -> usize {
        rows * self.row_bytes(cols)
    }

    /// Where row `row` of expert `expert` starts in a tensor
    /// `[cols, rows, experts]`, counted in bytes from the tensor's start:
    /// `expert * nb[2] + row * nb[1]`. 64-bit, because the caller may add
    /// it to a tensor's place in a file.
    pub fn expert_row_offset(self, cols: usize, rows: usize, expert: usize, row: usize) -> u64 {
        assert!(row < rows, "row {row} of {rows}");
        let row_bytes = self.row_bytes(cols) as u64;
        expert as u64 * rows as u64 * row_bytes + row as u64 * row_bytes
    }

    /// The bytes of expert `expert` in a tensor `[cols, rows, experts]`:
    /// a `rows` by `cols` matrix, to pass on to [`dequantize_row`] or
    /// [`dot_row`].
    ///
    /// # Panics
    ///
    /// If the tensor is too short to hold that expert.
    pub fn expert(self, tensor: &[u8], cols: usize, rows: usize, expert: usize) -> &[u8] {
        let bytes = self.expert_bytes(cols, rows);
        &tensor[expert * bytes..(expert + 1) * bytes]
    }
}

/// Runs one block decoder over whole blocks.
fn blocks<const B: usize, const V: usize>(
    bytes: &[u8],
    out: &mut [f32],
    block: fn(&[u8; B], &mut [f32; V]),
) {
    let (input, _) = bytes.as_chunks::<B>();
    let (output, _) = out.as_chunks_mut::<V>();
    for (from, to) in input.iter().zip(output) {
        block(from, to);
    }
}

/// Expands whole blocks to f32: `bytes` is `n` blocks and `out` receives
/// `n * block_values` values, bit for bit what ggml's `to_float` gives.
///
/// # Panics
///
/// If `bytes` is not whole blocks or `out` is not exactly their values.
pub fn dequantize_blocks(format: Format, bytes: &[u8], out: &mut [f32]) {
    assert!(
        bytes.len().is_multiple_of(format.block_bytes()),
        "{} data must be whole {}-byte blocks, got {} bytes",
        format.name(),
        format.block_bytes(),
        bytes.len()
    );
    assert_eq!(
        out.len(),
        bytes.len() / format.block_bytes() * format.block_values(),
        "{} blocks of {} bytes do not decode to {} values",
        format.name(),
        bytes.len(),
        out.len()
    );
    match format {
        Format::F32 => blocks(bytes, out, float::f32_block),
        Format::F16 => blocks(bytes, out, float::f16_block),
        Format::Bf16 => blocks(bytes, out, float::bf16_block),
        Format::Q4_0 => blocks(bytes, out, simple::q4_0_block),
        Format::Q8_0 => blocks(bytes, out, simple::q8_0_block),
        Format::Q2_0 => blocks(bytes, out, simple::q2_0_block),
        Format::Q4K => blocks(bytes, out, kquant::q4_k_block),
        Format::Q5K => blocks(bytes, out, kquant::q5_k_block),
        Format::Q6K => blocks(bytes, out, kquant::q6_k_block),
        Format::Iq2Xxs => blocks(bytes, out, iq::iq2_xxs_block),
        Format::Iq2Xs => blocks(bytes, out, iq::iq2_xs_block),
        Format::Iq2S => blocks(bytes, out, iq::iq2_s_block),
        Format::Iq3Xxs => blocks(bytes, out, iq::iq3_xxs_block),
        Format::Iq1S => blocks(bytes, out, iq::iq1_s_block),
        Format::Iq4Xs => blocks(bytes, out, iq::iq4_xs_block),
        Format::Mxfp4 => blocks(bytes, out, fp4::mxfp4_block),
        Format::Nvfp4 => blocks(bytes, out, fp4::nvfp4_block),
    }
}

/// The bytes of row `row` in a matrix of `cols`-value rows.
fn row_bytes(format: Format, matrix: &[u8], cols: usize, row: usize) -> &[u8] {
    let bytes = format.row_bytes(cols);
    &matrix[row * bytes..(row + 1) * bytes]
}

/// Expands row `row` of a matrix whose rows are `cols` values: `out`
/// receives the `cols` weights of that row. `matrix` is a 2-D tensor's
/// bytes, or one expert of a 3-D one ([`Format::expert`]).
///
/// # Panics
///
/// If `cols` is not whole blocks, the row is past the end of `matrix`, or
/// `out` is not `cols` long.
pub fn dequantize_row(format: Format, matrix: &[u8], cols: usize, row: usize, out: &mut [f32]) {
    assert_eq!(out.len(), cols, "a row is {cols} values");
    dequantize_blocks(format, row_bytes(format, matrix, cols, row), out);
}

/// Calls `each(weight, x)` for the weights of a row and the matching
/// entries of `x`, in column order, decoding one block at a time.
fn for_row(
    format: Format,
    matrix: &[u8],
    cols: usize,
    row: usize,
    x: &[f32],
    mut each: impl FnMut(f32, f32),
) {
    assert_eq!(x.len(), cols, "a row is {cols} values");
    let row = row_bytes(format, matrix, cols, row);
    let mut weights = [0.0f32; MAX_BLOCK_VALUES];
    let weights = &mut weights[..format.block_values()];
    for (block, x) in row
        .chunks_exact(format.block_bytes())
        .zip(x.chunks_exact(format.block_values()))
    {
        dequantize_blocks(format, block, weights);
        for (&w, &x) in weights.iter().zip(x) {
            each(w, x);
        }
    }
}

/// The dot product of row `row` with `x`, accumulated in f32: starting
/// from zero, `sum += w[c] * x[c]` for `c` from 0 up, each product and each
/// sum rounded to f32 on its own (no fused multiply-add).
///
/// This order is a definition, not ggml's: ggml's kernels sum a row in
/// several strided partial sums that differ by backend, so no one order is
/// "the reference". Use [`dot_row_f64`] to judge another kernel's result.
///
/// # Panics
///
/// As [`dequantize_row`], with `x` in place of `out`.
pub fn dot_row(format: Format, matrix: &[u8], cols: usize, row: usize, x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for_row(format, matrix, cols, row, x, |w, x| sum += w * x);
    sum
}

/// The dot product of row `row` with `x`, accumulated in f64 in column
/// order. Every product of two f32s is exact in f64, so the only error is
/// the rounding of the running sum, far below f32 precision.
///
/// # Panics
///
/// As [`dot_row`].
pub fn dot_row_f64(format: Format, matrix: &[u8], cols: usize, row: usize, x: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for_row(format, matrix, cols, row, x, |w, x| {
        sum += f64::from(w) * f64::from(x)
    });
    sum
}

#[cfg(test)]
mod tests;
