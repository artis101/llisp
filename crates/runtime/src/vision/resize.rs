//! The reference's Pillow-compatible bicubic resize on 8-bit RGB
//! (`resize_pillow` with fixed-point weights, horizontal pass first).
//! Reached only for images that would give more than 4096 rows.

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Per output sample: the first input sample, how many, and their
/// fixed-point weights (`ksize` per sample).
struct Weights {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn precompute(in_size: usize, out_size: usize) -> Weights {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut pre = vec![0.0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C truncation toward zero, then the clamps.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
        let n = xmax.saturating_sub(xmin);
        let row = &mut pre[xx * ksize..(xx + 1) * ksize];
        let mut ww = 0.0;
        for (x, w) in row.iter_mut().enumerate().take(n) {
            *w = cubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += *w;
        }
        if ww != 0.0 {
            for w in row.iter_mut().take(n) {
                *w /= ww;
            }
        }
        bounds.push((xmin, n));
    }
    let fxp = f64::from(1u32 << PRECISION_BITS);
    let weights = pre
        .iter()
        .map(|&w| (w * fxp + if w < 0.0 { -0.5 } else { 0.5 }) as i32)
        .collect();
    Weights {
        ksize,
        bounds,
        weights,
    }
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn horizontal(src: &[u8], in_w: usize, h: usize, out_w: usize) -> Vec<u8> {
    let wt = precompute(in_w, out_w);
    let mut out = vec![0u8; out_w * h * 3];
    for y in 0..h {
        let row = &src[y * in_w * 3..(y + 1) * in_w * 3];
        for xx in 0..out_w {
            let (xmin, n) = wt.bounds[xx];
            let k = &wt.weights[xx * wt.ksize..];
            let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
            for x in 0..n {
                for (c, s) in ss.iter_mut().enumerate() {
                    *s = s.wrapping_add(i32::from(row[(xmin + x) * 3 + c]) * k[x]);
                }
            }
            for c in 0..3 {
                out[(y * out_w + xx) * 3 + c] = clip8(ss[c] >> PRECISION_BITS);
            }
        }
    }
    out
}

fn vertical(src: &[u8], w: usize, in_h: usize, out_h: usize) -> Vec<u8> {
    let wt = precompute(in_h, out_h);
    let row_len = w * 3;
    let mut out = vec![0u8; row_len * out_h];
    let mut acc = vec![0i32; row_len];
    for yy in 0..out_h {
        let (ymin, n) = wt.bounds[yy];
        acc.fill(1 << (PRECISION_BITS - 1));
        for y in 0..n {
            let weight = wt.weights[yy * wt.ksize + y];
            let row = &src[(ymin + y) * row_len..(ymin + y + 1) * row_len];
            for (a, &p) in acc.iter_mut().zip(row) {
                *a = a.wrapping_add(i32::from(p) * weight);
            }
        }
        for (o, &a) in out[yy * row_len..(yy + 1) * row_len].iter_mut().zip(&acc) {
            *o = clip8(a >> PRECISION_BITS);
        }
    }
    out
}

/// `w x h` RGB pixels stretched to `out_w x out_h`.
pub(super) fn bicubic(w: usize, h: usize, src: &[u8], out_w: usize, out_h: usize) -> Vec<u8> {
    let horiz;
    let (src, w) = if out_w != w {
        horiz = horizontal(src, w, h, out_w);
        (&horiz[..], out_w)
    } else {
        (src, w)
    };
    if out_h != h {
        vertical(src, w, h, out_h)
    } else {
        src.to_vec()
    }
}
