//! A baseline JPEG decoder that gives the reference's pixels.
//!
//! The reference decodes images with stb_image (`stbi_load_from_memory`
//! forced to three channels), built for 64-bit ARM, where stb_image picks
//! its NEON kernels. This is a port of the parts of that decoder a
//! baseline sequential file reaches, kept close to the original so the two
//! can be read side by side:
//!
//! - Huffman decoding with the 9-bit fast tables, including the combined
//!   run/length/value table for small AC coefficients;
//! - the integer IDCT (`jidctint` derived). The NEON kernel the reference
//!   runs is the scalar one done in 16-bit lanes, so the 16-bit sums and
//!   the narrowing between the passes are kept, so that the two should
//!   agree even on coefficients that overflow (not checked against the
//!   reference for such input);
//! - "fancy" chroma upsampling (triangle filter, centred) for 2x1, 1x2 and
//!   2x2 subsampling, nearest neighbour for anything else;
//! - stb_image's reduced-precision fixed-point YCbCr to RGB. With three
//!   output channels the NEON version handles nothing (it only takes a step
//!   of four), so every pixel goes through the scalar code.
//!
//! Progressive, lossless, arithmetic-coded, 12-bit and four-channel files
//! are refused. Corrupt input is an error, never a panic.

use super::{Image, Result, VisionError};

/// The largest side accepted, a guard before allocating.
pub const MAX_SIDE: usize = 16384;

const FAST_BITS: u32 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const MARKER_NONE: u8 = 0xff;

fn err<T>(why: impl Into<String>) -> Result<T> {
    Err(VisionError::Jpeg(why.into()))
}

/// Decodes a baseline JPEG file to 8-bit RGB, row after row, top row
/// first, as the reference's stb_image call does.
pub fn decode_jpeg(bytes: &[u8]) -> Result<Image> {
    let mut jpeg = Box::new(Jpeg::new(bytes));
    jpeg.decode()?;
    jpeg.to_rgb()
}

struct Huffman {
    fast: [u8; FAST_SIZE],
    code: [u16; 256],
    values: [u8; 256],
    size: [u8; 257],
    maxcode: [u32; 18],
    delta: [i32; 17],
}

impl Huffman {
    fn empty() -> Huffman {
        Huffman {
            fast: [255; FAST_SIZE],
            code: [0; 256],
            values: [0; 256],
            size: [0; 257],
            // A table the file never defined matches no code.
            maxcode: [0xffff_ffff; 18],
            delta: [0; 17],
        }
    }

    /// `stbi__build_huffman`: canonical codes from the 16 counts.
    fn build(&mut self, count: &[usize; 16]) -> Result<()> {
        let mut k = 0usize;
        for (i, &n) in count.iter().enumerate() {
            for _ in 0..n {
                self.size[k] = (i + 1) as u8;
                k += 1;
                if k >= 257 {
                    return err("bad size list");
                }
            }
        }
        self.size[k] = 0;
        let mut code: u32 = 0;
        k = 0;
        for j in 1..=16u32 {
            self.delta[j as usize] = (k as i32).wrapping_sub(code as i32);
            if u32::from(self.size[k]) == j {
                while u32::from(self.size[k]) == j {
                    self.code[k] = code as u16;
                    code += 1;
                    k += 1;
                }
                if code > (1u32 << j) {
                    return err("bad code lengths");
                }
            }
            self.maxcode[j as usize] = code << (16 - j);
            code <<= 1;
        }
        self.maxcode[17] = 0xffff_ffff;
        self.fast = [255; FAST_SIZE];
        for i in 0..k {
            let s = u32::from(self.size[i]);
            if s <= FAST_BITS {
                let c = (usize::from(self.code[i])) << (FAST_BITS - s);
                let m = 1usize << (FAST_BITS - s);
                for j in 0..m {
                    self.fast[c + j] = i as u8;
                }
            }
        }
        Ok(())
    }

    /// `stbi__build_fast_ac`: run, size and value of short AC codes.
    fn fast_ac(&self) -> [i16; FAST_SIZE] {
        let mut table = [0i16; FAST_SIZE];
        for (i, entry) in table.iter_mut().enumerate() {
            let fast = self.fast[i];
            if fast < 255 {
                let rs = i32::from(self.values[fast as usize]);
                let run = (rs >> 4) & 15;
                let magbits = rs & 15;
                let len = i32::from(self.size[fast as usize]);
                if magbits != 0 && len + magbits <= FAST_BITS as i32 {
                    let mut k = (((i as i32) << len) & (FAST_SIZE as i32 - 1))
                        >> (FAST_BITS as i32 - magbits);
                    let m = 1 << (magbits - 1);
                    if k < m {
                        k += ((!0u32) << magbits) as i32 + 1;
                    }
                    if (-128..=127).contains(&k) {
                        *entry = (k * 256 + run * 16 + (len + magbits)) as i16;
                    }
                }
            }
        }
        table
    }
}

#[derive(Clone, Default)]
struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    hd: usize,
    ha: usize,
    dc_pred: i32,
    /// Effective samples, before the MCU padding.
    x: usize,
    y: usize,
    /// The decoded plane, padded to whole MCUs.
    w2: usize,
    h2: usize,
    data: Vec<u8>,
}

struct Jpeg<'a> {
    bytes: &'a [u8],
    at: usize,
    huff_dc: [Huffman; 4],
    huff_ac: [Huffman; 4],
    dequant: [[u16; 64]; 4],
    fast_ac: [[i16; FAST_SIZE]; 4],
    img_x: usize,
    img_y: usize,
    img_n: usize,
    h_max: usize,
    v_max: usize,
    mcu_x: usize,
    mcu_y: usize,
    comp: [Component; 4],
    code_buffer: u32,
    code_bits: i32,
    marker: u8,
    nomore: bool,
    jfif: bool,
    app14_color_transform: i32,
    rgb: usize,
    scan_n: usize,
    order: [usize; 4],
    restart_interval: i32,
    todo: i32,
}

const BMASK: [u32; 17] = [
    0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535,
];
const JBIAS: [i32; 16] = [
    0, -1, -3, -7, -15, -31, -63, -127, -255, -511, -1023, -2047, -4095, -8191, -16383, -32767,
];

/// Where the value at position `i` of the zigzag stream lives in the
/// row-major 8x8 block, with room for corrupt input to run past the end.
const DEZIGZAG: [u8; 64 + 15] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63,
];

fn is_restart(m: u8) -> bool {
    (0xd0..=0xd7).contains(&m)
}

impl<'a> Jpeg<'a> {
    fn new(bytes: &'a [u8]) -> Jpeg<'a> {
        Jpeg {
            bytes,
            at: 0,
            huff_dc: std::array::from_fn(|_| Huffman::empty()),
            huff_ac: std::array::from_fn(|_| Huffman::empty()),
            dequant: [[0; 64]; 4],
            fast_ac: [[0; FAST_SIZE]; 4],
            img_x: 0,
            img_y: 0,
            img_n: 0,
            h_max: 1,
            v_max: 1,
            mcu_x: 0,
            mcu_y: 0,
            comp: Default::default(),
            code_buffer: 0,
            code_bits: 0,
            marker: MARKER_NONE,
            nomore: false,
            jfif: false,
            app14_color_transform: -1,
            rgb: 0,
            scan_n: 0,
            order: [0; 4],
            restart_interval: 0,
            todo: 0,
        }
    }

    // Byte input: past the end every read is 0, as in stb_image.

    fn get8(&mut self) -> u8 {
        match self.bytes.get(self.at) {
            Some(&b) => {
                self.at += 1;
                b
            }
            None => 0,
        }
    }

    fn get16(&mut self) -> usize {
        let hi = usize::from(self.get8());
        (hi << 8) | usize::from(self.get8())
    }

    fn at_eof(&self) -> bool {
        self.at >= self.bytes.len()
    }

    fn skip(&mut self, n: usize) {
        self.at = self.at.saturating_add(n).min(self.bytes.len());
    }

    // Entropy-coded input.

    fn grow_buffer(&mut self) {
        loop {
            let b = if self.nomore {
                0
            } else {
                u32::from(self.get8())
            };
            if b == 0xff {
                let mut c = self.get8();
                while c == 0xff {
                    c = self.get8();
                }
                if c != 0 {
                    self.marker = c;
                    self.nomore = true;
                    return;
                }
            }
            let shift = 24 - self.code_bits;
            if (0..32).contains(&shift) {
                self.code_buffer |= b << shift;
            }
            self.code_bits += 8;
            if self.code_bits > 24 {
                return;
            }
        }
    }

    /// `stbi__jpeg_huff_decode`: a symbol, or `None` for a bad code.
    fn huff_decode(&mut self, table: usize, ac: bool) -> Option<i32> {
        if self.code_bits < 16 {
            self.grow_buffer();
        }
        let h = if ac {
            &self.huff_ac[table]
        } else {
            &self.huff_dc[table]
        };
        let c = ((self.code_buffer >> (32 - FAST_BITS)) as usize) & (FAST_SIZE - 1);
        let k = h.fast[c];
        if k < 255 {
            let s = i32::from(h.size[k as usize]);
            if s > self.code_bits {
                return None;
            }
            let value = h.values[k as usize];
            self.code_buffer <<= s;
            self.code_bits -= s;
            return Some(i32::from(value));
        }
        let temp = self.code_buffer >> 16;
        let mut k = FAST_BITS as usize + 1;
        while temp >= h.maxcode[k] {
            k += 1;
        }
        if k == 17 {
            self.code_bits -= 16;
            return None;
        }
        if k as i32 > self.code_bits {
            return None;
        }
        let c = (((self.code_buffer >> (32 - k)) & BMASK[k]) as i32) + h.delta[k];
        if !(0..256).contains(&c) {
            return None;
        }
        let value = h.values[c as usize];
        self.code_bits -= k as i32;
        self.code_buffer <<= k;
        Some(i32::from(value))
    }

    /// `stbi__extend_receive`: `n` bits as a signed value.
    fn extend_receive(&mut self, n: usize) -> i32 {
        if self.code_bits < n as i32 {
            self.grow_buffer();
        }
        if self.code_bits < n as i32 {
            return 0;
        }
        let sgn = (self.code_buffer >> 31) as i32;
        let mut k = self.code_buffer.rotate_left(n as u32);
        self.code_buffer = k & !BMASK[n];
        k &= BMASK[n];
        self.code_bits -= n as i32;
        (k as i32).wrapping_add(JBIAS[n] & (sgn - 1))
    }

    /// `stbi__jpeg_decode_block`: one block's coefficients, dequantized,
    /// in row-major order.
    fn decode_block(&mut self, data: &mut [i16; 64], n: usize) -> Result<()> {
        let (hd, ha, tq) = (self.comp[n].hd, self.comp[n].ha, self.comp[n].tq);
        if self.code_bits < 16 {
            self.grow_buffer();
        }
        let t = match self.huff_decode(hd, false) {
            Some(t @ 0..=15) => t as usize,
            _ => return err("bad huffman code"),
        };
        *data = [0; 64];
        let diff = if t != 0 { self.extend_receive(t) } else { 0 };
        let Some(dc) = self.comp[n].dc_pred.checked_add(diff) else {
            return err("bad delta");
        };
        self.comp[n].dc_pred = dc;
        let Ok(dc) = i16::try_from(i64::from(dc) * i64::from(self.dequant[tq][0])) else {
            return err("can't merge dc and ac");
        };
        data[0] = dc;

        let mut k = 1usize;
        loop {
            if self.code_bits < 16 {
                self.grow_buffer();
            }
            let c = ((self.code_buffer >> (32 - FAST_BITS)) as usize) & (FAST_SIZE - 1);
            let r = i32::from(self.fast_ac[ha][c]);
            if r != 0 {
                k += ((r >> 4) & 15) as usize;
                let s = r & 15;
                if s > self.code_bits {
                    return err("bad huffman code");
                }
                self.code_buffer <<= s;
                self.code_bits -= s;
                let zig = usize::from(DEZIGZAG[k]);
                k += 1;
                data[zig] = ((r >> 8).wrapping_mul(i32::from(self.dequant[tq][zig]))) as i16;
            } else {
                let Some(rs) = self.huff_decode(ha, true) else {
                    return err("bad huffman code");
                };
                let s = (rs & 15) as usize;
                let r = (rs >> 4) as usize;
                if s == 0 {
                    if rs != 0xf0 {
                        break;
                    }
                    k += 16;
                } else {
                    k += r;
                    let zig = usize::from(DEZIGZAG[k]);
                    k += 1;
                    let value = self.extend_receive(s);
                    data[zig] = (value.wrapping_mul(i32::from(self.dequant[tq][zig]))) as i16;
                }
            }
            if k >= 64 {
                break;
            }
        }
        Ok(())
    }

    // Markers and headers.

    fn get_marker(&mut self) -> u8 {
        if self.marker != MARKER_NONE {
            let x = self.marker;
            self.marker = MARKER_NONE;
            return x;
        }
        let mut x = self.get8();
        if x != 0xff {
            return MARKER_NONE;
        }
        // Fill bytes; past the end a read gives 0, which ends the loop.
        while x == 0xff {
            x = self.get8();
        }
        x
    }

    fn reset(&mut self) {
        self.code_bits = 0;
        self.code_buffer = 0;
        self.nomore = false;
        for comp in &mut self.comp {
            comp.dc_pred = 0;
        }
        self.marker = MARKER_NONE;
        self.todo = if self.restart_interval != 0 {
            self.restart_interval
        } else {
            0x7fff_ffff
        };
    }

    fn process_marker(&mut self, m: u8) -> Result<()> {
        match m {
            MARKER_NONE => return err("expected marker"),
            0xdd => {
                if self.get16() != 4 {
                    return err("bad DRI len");
                }
                self.restart_interval = self.get16() as i32;
                return Ok(());
            }
            0xdb => {
                let mut len = self.get16() as i64 - 2;
                while len > 0 {
                    let q = self.get8();
                    let (p, t) = (q >> 4, usize::from(q & 15));
                    if p > 1 {
                        return err("bad DQT type");
                    }
                    if t > 3 {
                        return err("bad DQT table");
                    }
                    for &zig in &DEZIGZAG[..64] {
                        self.dequant[t][usize::from(zig)] = if p == 1 {
                            self.get16() as u16
                        } else {
                            u16::from(self.get8())
                        };
                    }
                    len -= if p == 1 { 129 } else { 65 };
                }
                return if len == 0 { Ok(()) } else { err("bad DQT len") };
            }
            0xc4 => {
                let mut len = self.get16() as i64 - 2;
                while len > 0 {
                    let q = self.get8();
                    let (tc, th) = (q >> 4, usize::from(q & 15));
                    if tc > 1 || th > 3 {
                        return err("bad DHT header");
                    }
                    let mut sizes = [0usize; 16];
                    for size in &mut sizes {
                        *size = usize::from(self.get8());
                    }
                    let n: usize = sizes.iter().sum();
                    if n > 256 {
                        return err("bad DHT header");
                    }
                    len -= 17;
                    let mut values = [0u8; 256];
                    if tc == 0 {
                        self.huff_dc[th].build(&sizes)?;
                    } else {
                        self.huff_ac[th].build(&sizes)?;
                    }
                    for value in values.iter_mut().take(n) {
                        *value = self.get8();
                    }
                    if tc == 0 {
                        self.huff_dc[th].values = values;
                    } else {
                        self.huff_ac[th].values = values;
                        self.fast_ac[th] = self.huff_ac[th].fast_ac();
                    }
                    len -= n as i64;
                }
                return if len == 0 { Ok(()) } else { err("bad DHT len") };
            }
            _ => {}
        }
        if (0xe0..=0xef).contains(&m) || m == 0xfe {
            let len = self.get16();
            if len < 2 {
                return err(if m == 0xfe {
                    "bad COM len"
                } else {
                    "bad APP len"
                });
            }
            let mut len = len - 2;
            if m == 0xe0 && len >= 5 {
                let mut ok = true;
                for &c in b"JFIF\0" {
                    if self.get8() != c {
                        ok = false;
                    }
                }
                len -= 5;
                if ok {
                    self.jfif = true;
                }
            } else if m == 0xee && len >= 12 {
                let mut ok = true;
                for &c in b"Adobe\0" {
                    if self.get8() != c {
                        ok = false;
                    }
                }
                len -= 6;
                if ok {
                    self.get8();
                    self.get16();
                    self.get16();
                    self.app14_color_transform = i32::from(self.get8());
                    len -= 6;
                }
            }
            self.skip(len);
            return Ok(());
        }
        match m {
            0xc2 | 0xc6 | 0xca | 0xce => err("progressive JPEG is not supported"),
            0xc3 | 0xc5 | 0xc7 | 0xcb | 0xcd | 0xcf => err(format!(
                "JPEG process SOF{} is not supported (baseline sequential only)",
                m - 0xc0
            )),
            0xc9 | 0xcc => err("arithmetic-coded JPEG is not supported"),
            _ => err(format!("unknown marker 0xff{m:02x}")),
        }
    }

    fn process_scan_header(&mut self) -> Result<()> {
        let ls = self.get16();
        self.scan_n = usize::from(self.get8());
        if self.scan_n < 1 || self.scan_n > 4 || self.scan_n > self.img_n {
            return err("bad SOS component count");
        }
        if ls != 6 + 2 * self.scan_n {
            return err("bad SOS len");
        }
        for i in 0..self.scan_n {
            let id = self.get8();
            let q = self.get8();
            let Some(which) = (0..self.img_n).find(|&c| self.comp[c].id == id) else {
                return err("SOS names an unknown component");
            };
            self.comp[which].hd = usize::from(q >> 4);
            self.comp[which].ha = usize::from(q & 15);
            if self.comp[which].hd > 3 {
                return err("bad DC huff");
            }
            if self.comp[which].ha > 3 {
                return err("bad AC huff");
            }
            self.order[i] = which;
        }
        let spec_start = self.get8();
        let _spec_end = self.get8();
        let aa = self.get8();
        if spec_start != 0 || aa != 0 {
            return err("bad SOS");
        }
        Ok(())
    }

    fn process_frame_header(&mut self) -> Result<()> {
        let lf = self.get16();
        if lf < 11 {
            return err("bad SOF len");
        }
        if self.get8() != 8 {
            return err("only 8-bit JPEG is supported");
        }
        self.img_y = self.get16();
        if self.img_y == 0 {
            return err("JPEG without a height in the frame header is not supported");
        }
        self.img_x = self.get16();
        if self.img_x == 0 {
            return err("0 width");
        }
        if self.img_x > MAX_SIDE || self.img_y > MAX_SIDE {
            return err(format!(
                "{}x{} is larger than {MAX_SIDE} a side",
                self.img_x, self.img_y
            ));
        }
        let c = usize::from(self.get8());
        match c {
            1 | 3 => {}
            4 => return err("four-channel (CMYK/YCCK) JPEG is not supported"),
            _ => return err("bad component count"),
        }
        self.img_n = c;
        if lf != 8 + 3 * c {
            return err("bad SOF len");
        }
        self.rgb = 0;
        for i in 0..c {
            let id = self.get8();
            self.comp[i].id = id;
            if c == 3 && id == b"RGB"[i] {
                self.rgb += 1;
            }
            let q = self.get8();
            self.comp[i].h = usize::from(q >> 4);
            self.comp[i].v = usize::from(q & 15);
            if !(1..=4).contains(&self.comp[i].h) {
                return err("bad H");
            }
            if !(1..=4).contains(&self.comp[i].v) {
                return err("bad V");
            }
            self.comp[i].tq = usize::from(self.get8());
            if self.comp[i].tq > 3 {
                return err("bad TQ");
            }
        }
        self.h_max = (0..c).map(|i| self.comp[i].h).max().unwrap_or(1);
        self.v_max = (0..c).map(|i| self.comp[i].v).max().unwrap_or(1);
        for i in 0..c {
            if !self.h_max.is_multiple_of(self.comp[i].h) {
                return err("bad H");
            }
            if !self.v_max.is_multiple_of(self.comp[i].v) {
                return err("bad V");
            }
        }
        let (mcu_w, mcu_h) = (self.h_max * 8, self.v_max * 8);
        self.mcu_x = self.img_x.div_ceil(mcu_w);
        self.mcu_y = self.img_y.div_ceil(mcu_h);
        for i in 0..c {
            let comp = &mut self.comp[i];
            comp.x = (self.img_x * comp.h).div_ceil(self.h_max);
            comp.y = (self.img_y * comp.v).div_ceil(self.v_max);
            comp.w2 = self.mcu_x * comp.h * 8;
            comp.h2 = self.mcu_y * comp.v * 8;
            comp.data = vec![0; comp.w2 * comp.h2];
        }
        Ok(())
    }

    fn decode_header(&mut self) -> Result<()> {
        self.jfif = false;
        self.app14_color_transform = -1;
        self.marker = MARKER_NONE;
        if self.get_marker() != 0xd8 {
            return err("not a JPEG file (no SOI)");
        }
        let mut m = self.get_marker();
        while !matches!(m, 0xc0 | 0xc1) {
            self.process_marker(m)?;
            m = self.get_marker();
            while m == MARKER_NONE {
                if self.at_eof() {
                    return err("no SOF");
                }
                m = self.get_marker();
            }
        }
        self.process_frame_header()
    }

    /// Writes one block's pixels into component `n` at (`x`, `y`).
    fn put_block(&mut self, n: usize, x: usize, y: usize, data: &[i16; 64]) {
        let comp = &mut self.comp[n];
        let stride = comp.w2;
        idct_block(&mut comp.data[y * stride + x..], stride, data);
    }

    /// After a restart interval's MCUs: `false` when the data ends here.
    fn restart(&mut self) -> bool {
        self.todo -= 1;
        if self.todo <= 0 {
            if self.code_bits < 24 {
                self.grow_buffer();
            }
            if !is_restart(self.marker) {
                return false;
            }
            self.reset();
        }
        true
    }

    fn parse_entropy_coded_data(&mut self) -> Result<()> {
        self.reset();
        let mut data = [0i16; 64];
        if self.scan_n == 1 {
            let n = self.order[0];
            let w = self.comp[n].x.div_ceil(8);
            let h = self.comp[n].y.div_ceil(8);
            for j in 0..h {
                for i in 0..w {
                    self.decode_block(&mut data, n)?;
                    self.put_block(n, i * 8, j * 8, &data);
                    if !self.restart() {
                        return Ok(());
                    }
                }
            }
        } else {
            for j in 0..self.mcu_y {
                for i in 0..self.mcu_x {
                    for k in 0..self.scan_n {
                        let n = self.order[k];
                        for y in 0..self.comp[n].v {
                            for x in 0..self.comp[n].h {
                                let x2 = (i * self.comp[n].h + x) * 8;
                                let y2 = (j * self.comp[n].v + y) * 8;
                                self.decode_block(&mut data, n)?;
                                self.put_block(n, x2, y2, &data);
                            }
                        }
                    }
                    if !self.restart() {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    fn skip_junk_at_end(&mut self) -> u8 {
        while !self.at_eof() {
            let mut x = self.get8();
            while x == 0xff {
                if self.at_eof() {
                    return MARKER_NONE;
                }
                x = self.get8();
                if x != 0x00 && x != 0xff {
                    return x;
                }
            }
        }
        MARKER_NONE
    }

    /// `stbi__decode_jpeg_image`: every scan into the component planes.
    fn decode(&mut self) -> Result<()> {
        self.restart_interval = 0;
        self.decode_header()?;
        let mut m = self.get_marker();
        while m != 0xd9 {
            if m == 0xda {
                self.process_scan_header()?;
                self.parse_entropy_coded_data()?;
                if self.marker == MARKER_NONE {
                    self.marker = self.skip_junk_at_end();
                }
                m = self.get_marker();
                if is_restart(m) {
                    m = self.get_marker();
                }
            } else if m == 0xdc {
                let ld = self.get16();
                let nl = self.get16();
                if ld != 4 {
                    return err("bad DNL len");
                }
                if nl != self.img_y {
                    return err("bad DNL height");
                }
                m = self.get_marker();
            } else {
                self.process_marker(m)?;
                m = self.get_marker();
            }
        }
        Ok(())
    }

    /// `load_jpeg_image` with three output channels: upsampling and
    /// colour conversion, row by row.
    fn to_rgb(&self) -> Result<Image> {
        let (w, h, n) = (self.img_x, self.img_y, self.img_n);
        let is_rgb = n == 3 && (self.rgb == 3 || (self.app14_color_transform == 0 && !self.jfif));
        struct Resample {
            hs: usize,
            vs: usize,
            ystep: usize,
            ypos: usize,
            w_lores: usize,
            line0: usize,
            line1: usize,
        }
        let mut res: Vec<Resample> = (0..n)
            .map(|k| {
                let hs = self.h_max / self.comp[k].h;
                let vs = self.v_max / self.comp[k].v;
                Resample {
                    hs,
                    vs,
                    ystep: vs >> 1,
                    ypos: 0,
                    w_lores: w.div_ceil(hs),
                    line0: 0,
                    line1: 0,
                }
            })
            .collect();
        let mut linebufs: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; w + 3]).collect();
        let mut rgb8 = vec![0u8; w * h * 3];
        for (j, out) in rgb8.chunks_exact_mut(w * 3).enumerate() {
            debug_assert!(j < h);
            // Which component rows the resampler reads for this output row.
            let mut rows: [(usize, usize); 4] = [(0, 0); 4];
            for (k, r) in res.iter_mut().enumerate() {
                let y_bot = r.ystep >= (r.vs >> 1);
                rows[k] = if y_bot {
                    (r.line1, r.line0)
                } else {
                    (r.line0, r.line1)
                };
                r.ystep += 1;
                if r.ystep >= r.vs {
                    r.ystep = 0;
                    r.line0 = r.line1;
                    r.ypos += 1;
                    if r.ypos < self.comp[k].y {
                        r.line1 += self.comp[k].w2;
                    }
                }
            }
            for k in 0..n {
                let r = &res[k];
                let plane = &self.comp[k].data;
                let (near, far) = (&plane[rows[k].0..], &plane[rows[k].1..]);
                let line = &mut linebufs[k];
                match (r.hs, r.vs) {
                    (1, 1) => line[..w].copy_from_slice(&near[..w]),
                    (1, 2) => resample_v_2(line, near, far, r.w_lores),
                    (2, 1) => resample_h_2(line, near, r.w_lores),
                    (2, 2) => resample_hv_2(line, near, far, r.w_lores),
                    (hs, _) => {
                        for i in 0..r.w_lores {
                            for jj in 0..hs {
                                line[i * hs + jj] = near[i];
                            }
                        }
                    }
                }
            }
            if n == 3 {
                if is_rgb {
                    for i in 0..w {
                        out[3 * i] = linebufs[0][i];
                        out[3 * i + 1] = linebufs[1][i];
                        out[3 * i + 2] = linebufs[2][i];
                    }
                } else {
                    ycbcr_to_rgb_row(out, &linebufs[0][..w], &linebufs[1][..w], &linebufs[2][..w]);
                }
            } else {
                for i in 0..w {
                    let y = linebufs[0][i];
                    out[3 * i..3 * i + 3].copy_from_slice(&[y, y, y]);
                }
            }
        }
        Ok(Image {
            width: w,
            height: h,
            rgb8,
        })
    }
}

// The kernels.

fn div4(x: i32) -> u8 {
    (x >> 2) as u8
}

fn div16(x: i32) -> u8 {
    (x >> 4) as u8
}

/// `stbi__resample_row_v_2`.
fn resample_v_2(out: &mut [u8], near: &[u8], far: &[u8], w: usize) {
    for i in 0..w {
        out[i] = div4(3 * i32::from(near[i]) + i32::from(far[i]) + 2);
    }
}

/// `stbi__resample_row_h_2`.
fn resample_h_2(out: &mut [u8], input: &[u8], w: usize) {
    let px = |i: usize| i32::from(input[i]);
    if w == 1 {
        out[0] = input[0];
        out[1] = input[0];
        return;
    }
    out[0] = input[0];
    out[1] = div4(px(0) * 3 + px(1) + 2);
    let mut i = 1;
    while i < w - 1 {
        let n = 3 * px(i) + 2;
        out[i * 2] = div4(n + px(i - 1));
        out[i * 2 + 1] = div4(n + px(i + 1));
        i += 1;
    }
    out[i * 2] = div4(px(w - 2) * 3 + px(w - 1) + 2);
    out[i * 2 + 1] = input[w - 1];
}

/// `stbi__resample_row_hv_2` (the NEON version computes the same values).
fn resample_hv_2(out: &mut [u8], near: &[u8], far: &[u8], w: usize) {
    let col = |i: usize| 3 * i32::from(near[i]) + i32::from(far[i]);
    if w == 1 {
        let v = div4(col(0) + 2);
        out[0] = v;
        out[1] = v;
        return;
    }
    let mut t1 = col(0);
    out[0] = div4(t1 + 2);
    for i in 1..w {
        let t0 = t1;
        t1 = col(i);
        out[i * 2 - 1] = div16(3 * t0 + t1 + 8);
        out[i * 2] = div16(3 * t1 + t0 + 8);
    }
    out[w * 2 - 1] = div4(t1 + 2);
}

const fn float2fixed(x: f32) -> i32 {
    ((x * 4096.0 + 0.5) as i32) << 8
}

/// `stbi__YCbCr_to_RGB_row`, stb_image's reduced-precision conversion.
fn ycbcr_to_rgb_row(out: &mut [u8], y: &[u8], cb: &[u8], cr: &[u8]) {
    const CR_R: i32 = float2fixed(1.40200);
    const CR_G: i32 = -float2fixed(0.71414);
    const CB_G: i32 = -float2fixed(0.34414);
    const CB_B: i32 = float2fixed(1.77200);
    let clamp = |v: i32| v.clamp(0, 255) as u8;
    for (i, px) in out.chunks_exact_mut(3).enumerate() {
        let y_fixed = (i32::from(y[i]) << 20) + (1 << 19);
        let cr = i32::from(cr[i]) - 128;
        let cb = i32::from(cb[i]) - 128;
        let r = y_fixed + cr * CR_R;
        let g = y_fixed + cr * CR_G + ((cb * CB_G) & (0xffff_0000u32 as i32));
        let b = y_fixed + cb * CB_B;
        px[0] = clamp(r >> 20);
        px[1] = clamp(g >> 20);
        px[2] = clamp(b >> 20);
    }
}

const fn f2f(x: f32) -> i32 {
    (x * 4096.0 + 0.5) as i32
}

/// One 1-D pass of the integer IDCT over eight 16-bit inputs, as the NEON
/// kernel computes it: sums of two inputs wrap at 16 bits, products and
/// everything after are 32-bit. Returns the eight outputs before scaling.
/// The constants are stb_image's, digit for digit.
#[inline]
#[allow(clippy::excessive_precision)]
fn idct_1d(s: [i16; 8]) -> [i32; 8] {
    let wide = |v: i16| i32::from(v);
    let add16 = |a: i16, b: i16| wide(a.wrapping_add(b));
    let mul = |a: i32, c: i32| a.wrapping_mul(c);
    // Even part.
    let p1 = mul(add16(s[2], s[6]), f2f(0.5411961));
    let t2 = p1.wrapping_add(mul(wide(s[6]), f2f(-1.847759065)));
    let t3 = p1.wrapping_add(mul(wide(s[2]), f2f(0.765366865)));
    let t0 = add16(s[0], s[4]) << 12;
    let t1 = wide(s[0].wrapping_sub(s[4])) << 12;
    let x0 = t0.wrapping_add(t3);
    let x3 = t0.wrapping_sub(t3);
    let x1 = t1.wrapping_add(t2);
    let x2 = t1.wrapping_sub(t2);
    // Odd part.
    let sum17 = s[1].wrapping_add(s[7]);
    let sum35 = s[3].wrapping_add(s[5]);
    let p5 = mul(wide(sum17.wrapping_add(sum35)), f2f(1.175875602));
    let p1 = p5.wrapping_add(mul(wide(sum17), f2f(-0.899976223)));
    let p2 = p5.wrapping_add(mul(wide(sum35), f2f(-2.562915447)));
    let p3 = mul(add16(s[3], s[7]), f2f(-1.961570560));
    let p4 = mul(add16(s[1], s[5]), f2f(-0.390180644));
    let o0 = p1
        .wrapping_add(p3)
        .wrapping_add(mul(wide(s[7]), f2f(0.298631336)));
    let o1 = p2
        .wrapping_add(p4)
        .wrapping_add(mul(wide(s[5]), f2f(2.053119869)));
    let o2 = p2
        .wrapping_add(p3)
        .wrapping_add(mul(wide(s[3]), f2f(3.072711026)));
    let o3 = p1
        .wrapping_add(p4)
        .wrapping_add(mul(wide(s[1]), f2f(1.501321110)));
    [
        x0.wrapping_add(o3),
        x1.wrapping_add(o2),
        x2.wrapping_add(o1),
        x3.wrapping_add(o0),
        x3.wrapping_sub(o0),
        x2.wrapping_sub(o1),
        x1.wrapping_sub(o2),
        x0.wrapping_sub(o3),
    ]
}

/// `stbi__idct_simd` (NEON): the block's pixels, `stride` apart.
fn idct_block(out: &mut [u8], stride: usize, data: &[i16; 64]) {
    let mut block = *data;
    // The DC bias for the +128 level shift.
    block[0] = block[0].wrapping_add(1024);
    // Columns, then a rounding narrow to 16 bits by 10.
    let mut mid = [0i16; 64];
    for c in 0..8 {
        let col = std::array::from_fn(|r| block[r * 8 + c]);
        for (r, v) in idct_1d(col).into_iter().enumerate() {
            mid[r * 8 + c] = ((i64::from(v) + 512) >> 10) as i16;
        }
    }
    // Rows: a plain narrow by 16, then a rounding, saturating shift by 1.
    for r in 0..8 {
        let row = std::array::from_fn(|c| mid[r * 8 + c]);
        let o = &mut out[r * stride..r * stride + 8];
        for (c, v) in idct_1d(row).into_iter().enumerate() {
            let narrow = i32::from((v >> 16) as i16);
            o[c] = ((narrow + 1) >> 1).clamp(0, 255) as u8;
        }
    }
}
