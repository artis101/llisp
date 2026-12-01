//! Pixels: what the shell does to a picture, in plain Rust and nothing
//! else. Decode a JPEG, cut a region out, scale it down, draw a few simple
//! marks with a label, and write a JPEG again.
//!
//! Nothing here knows about cameras, models or the platform's media
//! hardware. It is the arithmetic under the shell's images: the runtime
//! decodes with it before embedding, and the image capabilities crop and
//! mark with it.

pub mod draw;
pub mod encode;
mod font;
pub mod jpeg;
pub mod resize;

use std::fmt;

/// Why pixels could not be read or written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PixelError {
    /// The JPEG file is corrupt or uses a feature the decoder lacks.
    Jpeg(String),
    /// The pixels or a region do not describe a picture.
    Raster(String),
}

impl fmt::Display for PixelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PixelError::Jpeg(why) | PixelError::Raster(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for PixelError {}

pub type Result<T> = std::result::Result<T, PixelError>;

/// An 8-bit RGB picture: `height` rows of `width` pixels of three bytes,
/// top row first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raster {
    pub width: usize,
    pub height: usize,
    pub rgb8: Vec<u8>,
}

impl Raster {
    /// A picture of one colour.
    pub fn filled(width: usize, height: usize, rgb: [u8; 3]) -> Raster {
        Raster {
            width,
            height,
            rgb8: rgb.repeat(width * height),
        }
    }

    /// The part of the picture from `(x, y)`, `width` by `height` pixels.
    pub fn crop(&self, x: usize, y: usize, width: usize, height: usize) -> Result<Raster> {
        if width == 0 || height == 0 || x + width > self.width || y + height > self.height {
            return Err(PixelError::Raster(format!(
                "{width}x{height} at {x},{y} is not inside {}x{}",
                self.width, self.height
            )));
        }
        let mut rgb8 = Vec::with_capacity(width * height * 3);
        for row in y..y + height {
            let start = (row * self.width + x) * 3;
            rgb8.extend_from_slice(&self.rgb8[start..start + width * 3]);
        }
        Ok(Raster {
            width,
            height,
            rgb8,
        })
    }

    /// The size this picture has once it fits within `max_width` by
    /// `max_height`, keeping its shape. Never larger than it is.
    pub fn fitted_size(&self, max_width: usize, max_height: usize) -> (usize, usize) {
        fit(self.width, self.height, max_width, max_height)
    }

    /// The picture scaled down to fit within `max_width` by `max_height`,
    /// keeping its shape. A picture that already fits is returned as it is:
    /// nothing is ever scaled up.
    pub fn fit_within(&self, max_width: usize, max_height: usize) -> Raster {
        let (width, height) = self.fitted_size(max_width, max_height);
        if (width, height) == (self.width, self.height) {
            return self.clone();
        }
        Raster {
            width,
            height,
            rgb8: resize::bicubic(self.width, self.height, &self.rgb8, width, height),
        }
    }
}

/// `width` by `height` scaled down to fit the box, keeping the shape and at
/// least one pixel a side.
pub fn fit(width: usize, height: usize, max_width: usize, max_height: usize) -> (usize, usize) {
    if width <= max_width && height <= max_height {
        return (width, height);
    }
    let scale = (max_width as f64 / width as f64).min(max_height as f64 / height as f64);
    (
        ((width as f64 * scale).round() as usize).clamp(1, max_width),
        ((height as f64 * scale).round() as usize).clamp(1, max_height),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: usize, height: usize) -> Raster {
        let mut rgb8 = Vec::new();
        for y in 0..height {
            for x in 0..width {
                rgb8.extend_from_slice(&[(x * 255 / width) as u8, (y * 255 / height) as u8, 90]);
            }
        }
        Raster {
            width,
            height,
            rgb8,
        }
    }

    #[test]
    fn a_crop_takes_exactly_the_region_and_refuses_one_outside() {
        let picture = gradient(40, 30);
        let part = picture.crop(10, 5, 4, 3).unwrap();
        assert_eq!((part.width, part.height), (4, 3));
        assert_eq!(
            &part.rgb8[..3],
            &picture.rgb8[(5 * 40 + 10) * 3..(5 * 40 + 10) * 3 + 3]
        );
        assert!(picture.crop(38, 0, 4, 3).is_err());
        assert!(picture.crop(0, 0, 0, 3).is_err());
    }

    #[test]
    fn fitting_keeps_the_shape_and_never_scales_up() {
        assert_eq!(fit(2688, 1512, 640, 480), (640, 360));
        assert_eq!(fit(1000, 1000, 640, 480), (480, 480));
        assert_eq!(fit(300, 200, 640, 480), (300, 200));
        let small = gradient(100, 50);
        assert_eq!(small.fit_within(640, 480), small);
        let big = gradient(1280, 720).fit_within(640, 480);
        assert_eq!((big.width, big.height), (640, 360));
        assert_eq!(big.rgb8.len(), 640 * 360 * 3);
    }
}
