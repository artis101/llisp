//! Simple marks on a picture: a rectangle, an ellipse, an arrow, a label.
//! Lines are drawn with a round brush, labels in a box so they read on any
//! background.

use crate::{Raster, font};

/// A colour as red, green and blue.
pub type Rgb = [u8; 3];

/// The colour marks are drawn in unless told otherwise: a strong magenta,
/// rare in homes and in the outdoors.
pub const MARK: Rgb = [255, 32, 160];

impl Raster {
    fn set(&mut self, x: i64, y: i64, color: Rgb) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let at = (y as usize * self.width + x as usize) * 3;
        self.rgb8[at..at + 3].copy_from_slice(&color);
    }

    /// A filled disc of `radius` around a point.
    fn dot(&mut self, x: f64, y: f64, radius: f64, color: Rgb) {
        let r = radius.max(0.5);
        let (x0, x1) = ((x - r).floor() as i64, (x + r).ceil() as i64);
        let (y0, y1) = ((y - r).floor() as i64, (y + r).ceil() as i64);
        for py in y0..=y1 {
            for px in x0..=x1 {
                let (dx, dy) = (px as f64 - x, py as f64 - y);
                if dx * dx + dy * dy <= r * r {
                    self.set(px, py, color);
                }
            }
        }
    }

    /// A straight line `thickness` pixels wide.
    pub fn line(&mut self, from: (f64, f64), to: (f64, f64), thickness: f64, color: Rgb) {
        let (dx, dy) = (to.0 - from.0, to.1 - from.1);
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
        for step in 0..=steps {
            let t = step as f64 / steps as f64;
            self.dot(from.0 + dx * t, from.1 + dy * t, thickness / 2.0, color);
        }
    }

    /// The outline of the rectangle with these corners.
    pub fn rectangle(&mut self, a: (f64, f64), b: (f64, f64), thickness: f64, color: Rgb) {
        let corners = [(a.0, a.1), (b.0, a.1), (b.0, b.1), (a.0, b.1)];
        for i in 0..4 {
            self.line(corners[i], corners[(i + 1) % 4], thickness, color);
        }
    }

    /// The outline of the ellipse that fills the rectangle with these
    /// corners.
    pub fn ellipse(&mut self, a: (f64, f64), b: (f64, f64), thickness: f64, color: Rgb) {
        let (cx, cy) = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
        let (rx, ry) = ((b.0 - a.0).abs() / 2.0, (b.1 - a.1).abs() / 2.0);
        let steps = ((rx + ry) * 4.0).ceil().max(16.0) as usize;
        for step in 0..steps {
            let t = step as f64 / steps as f64 * std::f64::consts::TAU;
            self.dot(cx + rx * t.cos(), cy + ry * t.sin(), thickness / 2.0, color);
        }
    }

    /// A line from `from` with a head at `to`, pointing at it.
    pub fn arrow(&mut self, from: (f64, f64), to: (f64, f64), thickness: f64, color: Rgb) {
        self.line(from, to, thickness, color);
        let length = ((to.0 - from.0).powi(2) + (to.1 - from.1).powi(2)).sqrt();
        if length < 1.0 {
            return;
        }
        let head = (thickness * 5.0).max(10.0).min(length * 0.6);
        let angle = (from.1 - to.1).atan2(from.0 - to.0);
        for side in [-0.45f64, 0.45] {
            let a = angle + side;
            self.line(
                to,
                (to.0 + head * a.cos(), to.1 + head * a.sin()),
                thickness,
                color,
            );
        }
    }

    /// `text` in capitals, `scale` pixels a font pixel, on a dark box whose
    /// top-left corner is at `(x, y)`, moved inside the picture if it would
    /// fall outside.
    pub fn label(&mut self, x: f64, y: f64, text: &str, scale: usize, color: Rgb) {
        let scale = scale.max(1);
        let text: String = text.chars().take(40).collect();
        let pad = scale;
        let width = (text.chars().count() * (font::WIDTH + 1) * scale + pad * 2) as i64;
        let height = ((font::HEIGHT + 2) * scale) as i64;
        let x = (x as i64).clamp(0, (self.width as i64 - width).max(0));
        let y = (y as i64).clamp(0, (self.height as i64 - height).max(0));
        for py in y..y + height {
            for px in x..x + width {
                self.set(px, py, [16, 16, 16]);
            }
        }
        for (i, c) in text.chars().enumerate() {
            let left = x + pad as i64 + (i * (font::WIDTH + 1) * scale) as i64;
            for (row, bits) in font::glyph(c).iter().enumerate() {
                for (column, bit) in bits.bytes().enumerate() {
                    if bit != b'#' {
                        continue;
                    }
                    for sy in 0..scale {
                        for sx in 0..scale {
                            self.set(
                                left + (column * scale + sx) as i64,
                                y + ((row + 1) * scale + sy) as i64,
                                color,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(picture: &Raster, x: usize, y: usize) -> bool {
        let at = (y * picture.width + x) * 3;
        picture.rgb8[at..at + 3] == MARK
    }

    #[test]
    fn a_rectangle_draws_its_edges_and_leaves_the_inside() {
        let mut picture = Raster::filled(100, 80, [0, 0, 0]);
        picture.rectangle((20.0, 10.0), (60.0, 50.0), 3.0, MARK);
        assert!(lit(&picture, 20, 30) && lit(&picture, 60, 30));
        assert!(lit(&picture, 40, 10) && lit(&picture, 40, 50));
        assert!(!lit(&picture, 40, 30));
        assert!(!lit(&picture, 5, 5));
    }

    #[test]
    fn an_ellipse_passes_through_its_sides_and_an_arrow_reaches_its_point() {
        let mut picture = Raster::filled(100, 80, [0, 0, 0]);
        picture.ellipse((20.0, 10.0), (80.0, 70.0), 3.0, MARK);
        assert!(lit(&picture, 20, 40) && lit(&picture, 80, 40) && lit(&picture, 50, 10));
        assert!(!lit(&picture, 50, 40));
        let mut picture = Raster::filled(100, 80, [0, 0, 0]);
        picture.arrow((10.0, 70.0), (80.0, 20.0), 3.0, MARK);
        assert!(lit(&picture, 80, 20));
    }

    #[test]
    fn marks_off_the_picture_are_clipped_and_a_label_stays_inside() {
        let mut picture = Raster::filled(60, 40, [0, 0, 0]);
        picture.line((-50.0, -50.0), (200.0, 200.0), 4.0, MARK);
        picture.label(55.0, 35.0, "dog", 2, MARK);
        assert_eq!(picture.rgb8.len(), 60 * 40 * 3);
    }
}
