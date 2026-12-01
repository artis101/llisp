//! A baseline JPEG encoder: the standard tables of the JPEG specification
//! (Annex K), one quantization and one pair of Huffman tables for all three
//! components, and no chroma subsampling, so thin coloured lines keep their
//! colour. Small and plain rather than small files.

use crate::Raster;

/// The quality pictures are written at unless told otherwise.
pub const QUALITY: u8 = 85;

/// Annex K, table K.1: luminance quantization, in natural order.
const QUANT: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, //
    12, 12, 14, 19, 26, 58, 60, 55, //
    14, 13, 16, 24, 40, 57, 69, 56, //
    14, 17, 22, 29, 51, 87, 80, 62, //
    18, 22, 37, 56, 68, 109, 103, 77, //
    24, 35, 55, 64, 81, 104, 113, 92, //
    49, 64, 78, 87, 103, 121, 120, 101, //
    72, 92, 95, 98, 112, 100, 103, 99,
];

/// The natural index of each coefficient in zigzag order.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Annex K, table K.3: luminance DC, codes per length and the values.
const DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_VALUES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// Annex K, table K.5: luminance AC.
const AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_VALUES: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// A Huffman table as codes: `(code, length)` by symbol.
struct Codes([(u16, u8); 256]);

impl Codes {
    /// The canonical codes for a table given as counts per length.
    fn new(bits: &[u8; 16], values: &[u8]) -> Codes {
        let mut codes = [(0u16, 0u8); 256];
        let mut code = 0u16;
        let mut k = 0;
        for (length, &count) in bits.iter().enumerate() {
            for _ in 0..count {
                codes[values[k] as usize] = (code, length as u8 + 1);
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        Codes(codes)
    }
}

/// Bits out, with 0xFF bytes stuffed.
struct Bits {
    out: Vec<u8>,
    buffer: u32,
    count: u32,
}

impl Bits {
    fn put(&mut self, value: u16, length: u8) {
        if length == 0 {
            return;
        }
        self.buffer = (self.buffer << length) | (u32::from(value) & ((1 << length) - 1));
        self.count += u32::from(length);
        while self.count >= 8 {
            self.count -= 8;
            let byte = (self.buffer >> self.count) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    /// Pad the last byte with ones, as the specification asks.
    fn finish(&mut self) {
        if self.count > 0 {
            let pad = 8 - self.count as u8;
            self.put((1 << pad) - 1, pad);
        }
    }
}

/// The quantization table scaled for `quality` (1 to 100), as libjpeg
/// scales it.
fn quant(quality: u8) -> [u16; 64] {
    let quality = u32::from(quality.clamp(1, 100));
    let scale = if quality < 50 {
        5000 / quality
    } else {
        200 - 2 * quality
    };
    QUANT.map(|q| ((u32::from(q) * scale + 50) / 100).clamp(1, 255) as u16)
}

/// The forward DCT of one block, as written in the specification.
fn dct(block: &[f32; 64], cos: &[[f32; 8]; 8]) -> [f32; 64] {
    let mut rows = [0f32; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += block[y * 8 + x] * cos[u][x];
            }
            rows[y * 8 + u] = sum;
        }
    }
    let mut out = [0f32; 64];
    for u in 0..8 {
        for v in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += rows[y * 8 + u] * cos[v][y];
            }
            out[v * 8 + u] = sum;
        }
    }
    out
}

/// How many bits `value` takes, and those bits as JPEG writes a negative.
fn magnitude(value: i32) -> (u16, u8) {
    let size = (32 - value.unsigned_abs().leading_zeros()) as u8;
    let bits = if value < 0 { value - 1 } else { value };
    (bits as u16 & ((1u32 << size) - 1) as u16, size)
}

/// Write `picture` as a baseline JPEG file.
pub fn jpeg(picture: &Raster, quality: u8) -> Vec<u8> {
    let (width, height) = (picture.width, picture.height);
    let table = quant(quality);
    let dc = Codes::new(&DC_BITS, &DC_VALUES);
    let ac = Codes::new(&AC_BITS, &AC_VALUES);

    // cos[u][x] with the 1/2 C(u) factor folded in, so two passes give the
    // 1/4 C(u) C(v) of the specification.
    let mut cos = [[0f32; 8]; 8];
    for (u, row) in cos.iter_mut().enumerate() {
        let c = if u == 0 {
            std::f32::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        for (x, value) in row.iter_mut().enumerate() {
            *value =
                0.5 * c * ((2.0 * x as f32 + 1.0) * u as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }

    let mut out = Vec::with_capacity(width * height / 2 + 1024);
    out.extend_from_slice(&[0xFF, 0xD8]);
    // JFIF, so every viewer takes the colours as YCbCr.
    out.extend_from_slice(&[
        0xFF, 0xE0, 0, 16, b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
    ]);
    out.extend_from_slice(&[0xFF, 0xDB, 0, 67, 0]);
    out.extend(ZIGZAG.iter().map(|&i| table[i] as u8));
    let (w, h) = (width as u16, height as u16);
    out.extend_from_slice(&[0xFF, 0xC0, 0, 17, 8]);
    out.extend_from_slice(&h.to_be_bytes());
    out.extend_from_slice(&w.to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    let dht_len = 2 + 1 + 16 + DC_VALUES.len() + 1 + 16 + AC_VALUES.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(dht_len as u16).to_be_bytes());
    out.push(0x00);
    out.extend_from_slice(&DC_BITS);
    out.extend_from_slice(&DC_VALUES);
    out.push(0x10);
    out.extend_from_slice(&AC_BITS);
    out.extend_from_slice(&AC_VALUES);
    out.extend_from_slice(&[0xFF, 0xDA, 0, 12, 3, 1, 0, 2, 0, 3, 0, 0, 63, 0]);

    let mut bits = Bits {
        out,
        buffer: 0,
        count: 0,
    };
    let mut previous = [0i32; 3];
    let mut planes = [[0f32; 64]; 3];
    for by in (0..height).step_by(8) {
        for bx in (0..width).step_by(8) {
            // One block of each component, the edge pixels repeated past
            // the picture.
            for y in 0..8 {
                for x in 0..8 {
                    let (px, py) = ((bx + x).min(width - 1), (by + y).min(height - 1));
                    let at = (py * width + px) * 3;
                    let [r, g, b] = [0, 1, 2].map(|c| f32::from(picture.rgb8[at + c]));
                    planes[0][y * 8 + x] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    planes[1][y * 8 + x] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                    planes[2][y * 8 + x] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                }
            }
            for (component, plane) in planes.iter().enumerate() {
                let coefficients = dct(plane, &cos);
                let mut zz = [0i32; 64];
                for (k, &natural) in ZIGZAG.iter().enumerate() {
                    zz[k] = (coefficients[natural] / f32::from(table[natural])).round() as i32;
                }
                let diff = zz[0] - previous[component];
                previous[component] = zz[0];
                let (value, size) = magnitude(diff);
                let (code, length) = dc.0[size as usize];
                bits.put(code, length);
                bits.put(value, size);
                let mut run = 0;
                for &coefficient in &zz[1..] {
                    if coefficient == 0 {
                        run += 1;
                        continue;
                    }
                    while run > 15 {
                        let (code, length) = ac.0[0xF0];
                        bits.put(code, length);
                        run -= 16;
                    }
                    let (value, size) = magnitude(coefficient);
                    let (code, length) = ac.0[(run << 4) | size as usize];
                    bits.put(code, length);
                    bits.put(value, size);
                    run = 0;
                }
                if run > 0 {
                    let (code, length) = ac.0[0x00];
                    bits.put(code, length);
                }
            }
        }
    }
    bits.finish();
    let mut out = bits.out;
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jpeg;

    #[test]
    fn the_standard_tables_add_up() {
        let dc: usize = DC_BITS.iter().map(|&n| n as usize).sum();
        let ac: usize = AC_BITS.iter().map(|&n| n as usize).sum();
        assert_eq!(dc, DC_VALUES.len());
        assert_eq!(ac, AC_VALUES.len());
        let mut zigzag = ZIGZAG;
        zigzag.sort();
        assert_eq!(zigzag, std::array::from_fn(|i| i));
    }

    fn scene(width: usize, height: usize) -> Raster {
        let mut rgb8 = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let red = x > width / 3 && x < width / 2 && y > height / 4 && y < height / 2;
                rgb8.extend_from_slice(&if red {
                    [220, 30, 40]
                } else {
                    [
                        (x * 200 / width) as u8 + 20,
                        (y * 200 / height) as u8 + 20,
                        120,
                    ]
                });
            }
        }
        Raster {
            width,
            height,
            rgb8,
        }
    }

    /// Peak signal to noise, in decibels.
    fn psnr(a: &Raster, b: &Raster) -> f64 {
        let mse: f64 = a
            .rgb8
            .iter()
            .zip(&b.rgb8)
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum::<f64>()
            / a.rgb8.len() as f64;
        10.0 * (255.0f64.powi(2) / mse.max(1e-9)).log10()
    }

    #[test]
    fn what_it_writes_the_decoder_reads_back_close_to_the_original() {
        // Sizes that are and are not multiples of eight.
        for (width, height) in [(64, 48), (101, 37), (1, 1), (640, 360)] {
            let picture = scene(width, height);
            let file = jpeg(&picture, QUALITY);
            let back = jpeg::decode(&file).unwrap();
            assert_eq!((back.width, back.height), (width, height));
            let quality = psnr(&picture, &back);
            assert!(quality > 30.0, "{width}x{height}: {quality:.1} dB");
        }
    }

    #[test]
    fn a_lower_quality_is_a_smaller_file() {
        let picture = scene(320, 180);
        assert!(jpeg(&picture, 40).len() < jpeg(&picture, 95).len());
    }
}
