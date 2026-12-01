//! The vision projector: an image in, the rows the language model reads
//! in its place out.
//!
//! The mmproj file (`clip`, projector type `inkling2v`) holds a ViT with a
//! class token, a learned 32x32 position table and 2D rotary positions,
//! and a two-layer projector after a 2x2 patch merge. The path, as the
//! reference runs it:
//!
//! 1. decode the file to 8-bit RGB with stb_image ([`decode_jpeg`] ports
//!    the baseline JPEG part of it);
//! 2. shrink the image only when it would give more than 4096 rows
//!    (Pillow-style bicubic, to sides that are multiples of 40);
//! 3. pad right and bottom to multiples of 40 and map each byte to
//!    `(v - 127.5) / 127.5`, the padding included (it starts as -1, so it
//!    becomes -1.0078);
//! 4. 20x20 patches, the position table resized bilinearly to the patch
//!    grid, the class token in front, 23 pre-norm blocks;
//! 5. drop the class token, concatenate each 2x2 group of patches, then
//!    `mm.2 . gelu(mm.1 . x)`.
//!
//! An image of `W x H` (after padding) gives `(W / 40) * (H / 40)` rows of
//! 2304 values, row-major over the merged grid.
//!
//! `LLISP_IMAGE_TOKENS=<n>` lowers the 4096 of step 2 to `n`: an image
//! that would give more rows is shrunk the same way, to the largest size
//! that gives at most `n`. Fewer rows are cheaper for the language model
//! to read, and show it less of the image. Read when the projector loads.
//!
//! On a Mac with a Metal device the encoder runs there (`device.rs`), on
//! the file's own weight bytes, one command buffer for the whole image.
//! Elsewhere, or with `LLISP_CPU` set, it runs on the processor in f32
//! (`vit.rs`, the definition of the arithmetic), with the weights
//! expanded to f32 when the file is opened (about 1.3 GB).

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod device;
/// The decoder and resize live with the rest of the pixel code.
mod resize {
    pub use llisp_pixels::resize::bicubic;
}
mod vit;

#[cfg(test)]
mod tests;

use std::{fmt, path::Path};

use crate::gguf::GgufError;

pub use llisp_pixels::jpeg::MAX_SIDE;

/// Decodes a baseline JPEG file to 8-bit RGB, as the reference's stb_image
/// call does. The decoder is [`llisp_pixels::jpeg`].
pub fn decode_jpeg(bytes: &[u8]) -> Result<Image> {
    llisp_pixels::jpeg::decode(bytes).map_err(|error| VisionError::Jpeg(error.to_string()))
}
pub use vit::{Hparams, Projector};

/// Why an image could not be read or embedded, or a file loaded.
#[derive(Debug)]
pub enum VisionError {
    Gguf(GgufError),
    Io(std::io::Error),
    /// The file is a GGUF file and not this projector.
    Invalid(String),
    /// The JPEG file is corrupt or uses a feature this decoder lacks.
    Jpeg(String),
    /// The pixels do not describe an image this projector takes.
    Image(String),
    /// The device failed to run the encoder.
    Device(String),
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VisionError::Gguf(error) => write!(f, "{error}"),
            VisionError::Io(error) => write!(f, "vision: {error}"),
            VisionError::Invalid(why) => write!(f, "vision: {why}"),
            VisionError::Jpeg(why) => write!(f, "jpeg: {why}"),
            VisionError::Image(why) => write!(f, "image: {why}"),
            VisionError::Device(why) => write!(f, "vision device: {why}"),
        }
    }
}

impl std::error::Error for VisionError {}

impl From<GgufError> for VisionError {
    fn from(error: GgufError) -> Self {
        VisionError::Gguf(error)
    }
}

impl From<std::io::Error> for VisionError {
    fn from(error: std::io::Error) -> Self {
        VisionError::Io(error)
    }
}

pub type Result<T> = std::result::Result<T, VisionError>;

/// An 8-bit RGB image: `height` rows of `width` pixels of three bytes,
/// top row first.
pub type Image = llisp_pixels::Raster;

/// What the projector gives for one image: `rows` embeddings of `width`
/// values, one after another.
#[derive(Debug, Clone, PartialEq)]
pub struct Embeddings {
    pub rows: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

impl Embeddings {
    /// Embedding `row`.
    pub fn row(&self, row: usize) -> &[f32] {
        &self.data[row * self.width..(row + 1) * self.width]
    }
}

impl Projector {
    /// Decodes a JPEG file and embeds it.
    pub fn embed_jpeg(&self, bytes: &[u8]) -> Result<Embeddings> {
        let image = decode_jpeg(bytes)?;
        self.embed_rgb(image.width, image.height, &image.rgb8)
    }

    /// Opens the projector file. Shorthand for [`Projector::load`].
    pub fn open(path: impl AsRef<Path>) -> Result<Projector> {
        Projector::load(path.as_ref())
    }
}

/// The side multiple images are padded (or resized) to: a patch times the
/// merge factor.
pub const ALIGN: usize = 40;

/// The most rows an image may give before the reference shrinks it.
pub const MAX_TOKENS: usize = 4096;

fn align(x: usize) -> usize {
    x.div_ceil(ALIGN) * ALIGN
}

/// The size an image is embedded at before padding: its own, or the
/// smaller one the reference resizes it to when it would give more than
/// [`MAX_TOKENS`] rows (`calc_size_preserved_ratio`).
pub fn embed_size(width: usize, height: usize) -> (usize, usize) {
    embed_size_within(width, height, MAX_TOKENS)
}

/// [`embed_size`] with another most rows than [`MAX_TOKENS`].
pub fn embed_size_within(width: usize, height: usize, max_tokens: usize) -> (usize, usize) {
    let max_pixels = (max_tokens.max(1) * ALIGN * ALIGN) as u64;
    if (align(width) as u64) * (align(height) as u64) <= max_pixels {
        return (width, height);
    }
    let f = ALIGN as f32;
    let round_by = |x: usize| ((x as f32 / f).round() as usize) * ALIGN;
    let floor_by = |x: f32| ((x / f).floor() as usize) * ALIGN;
    let mut w_bar = ALIGN.max(round_by(width));
    let mut h_bar = ALIGN.max(round_by(height));
    if (h_bar as u64) * (w_bar as u64) > max_pixels {
        let beta = (height as f32 * width as f32 / max_pixels as f32).sqrt();
        h_bar = ALIGN.max(floor_by(height as f32 / beta));
        w_bar = ALIGN.max(floor_by(width as f32 / beta));
    }
    (w_bar, h_bar)
}

/// How many rows an image of this size gives.
pub fn tokens_for(width: usize, height: usize) -> usize {
    tokens_within(width, height, MAX_TOKENS)
}

/// [`tokens_for`] with another most rows than [`MAX_TOKENS`].
pub fn tokens_within(width: usize, height: usize, max_tokens: usize) -> usize {
    let (w, h) = embed_size_within(width, height, max_tokens);
    (align(w) / ALIGN) * (align(h) / ALIGN)
}

/// The most rows `LLISP_IMAGE_TOKENS` allows an image, if it is set:
/// a count from 1 to [`MAX_TOKENS`].
pub fn max_tokens_from_env() -> Result<Option<usize>> {
    match std::env::var("LLISP_IMAGE_TOKENS") {
        Err(_) => Ok(None),
        Ok(text) => match text.trim().parse::<usize>() {
            Ok(n) if (1..=MAX_TOKENS).contains(&n) => Ok(Some(n)),
            _ => Err(VisionError::Invalid(format!(
                "LLISP_IMAGE_TOKENS is `{text}`, not a count from 1 to {MAX_TOKENS}"
            ))),
        },
    }
}

/// Normalized pixels, planar (`[3][H][W]`), with `W` and `H` padded to
/// multiples of [`ALIGN`]: the encoder's input. Returns the padded size
/// too.
#[cfg(test)]
fn preprocess(width: usize, height: usize, rgb8: &[u8]) -> Result<(usize, usize, Vec<f32>)> {
    preprocess_within(width, height, rgb8, MAX_TOKENS)
}

/// [`preprocess`] with another most rows than [`MAX_TOKENS`].
fn preprocess_within(
    width: usize,
    height: usize,
    rgb8: &[u8],
    max_tokens: usize,
) -> Result<(usize, usize, Vec<f32>)> {
    if width == 0 || height == 0 {
        return Err(VisionError::Image(format!(
            "{width}x{height} has no pixels"
        )));
    }
    if width > MAX_SIDE || height > MAX_SIDE {
        return Err(VisionError::Image(format!(
            "{width}x{height} is larger than {MAX_SIDE} a side"
        )));
    }
    if rgb8.len() != width * height * 3 {
        return Err(VisionError::Image(format!(
            "{} bytes are not {width}x{height} RGB pixels",
            rgb8.len()
        )));
    }
    let (w, h) = embed_size_within(width, height, max_tokens);
    let resized;
    let src = if (w, h) == (width, height) {
        rgb8
    } else {
        resized = resize::bicubic(width, height, rgb8, w, h);
        &resized[..]
    };
    let (pw, ph) = (align(w), align(h));
    // Mean and deviation 0.5 of 255 per channel, as the file says.
    let (mean, std) = (127.5f32, 127.5f32);
    let pad = (-1.0f32 - mean) / std;
    let mut planes = vec![pad; 3 * pw * ph];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let v = f32::from(src[(y * w + x) * 3 + c]);
                planes[c * pw * ph + y * pw + x] = (v - mean) / std;
            }
        }
    }
    Ok((pw, ph, planes))
}
