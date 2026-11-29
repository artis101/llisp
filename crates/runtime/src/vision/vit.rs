//! The encoder graph (`mtmd_graph_inkling2v`) and the projector after it,
//! on the processor in f32: the definition of the arithmetic, which the
//! device path (`device.rs`) follows.
//!
//! Every position goes through each weight matrix at once, so the work is
//! matrix products, spread over the cores in blocks of rows and columns.

use std::{
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{ALIGN, Embeddings, MAX_TOKENS, Result, VisionError, preprocess_within};
use crate::{
    gguf::{Gguf, TensorInfo},
    quant::{self, Format},
};

/// The projector type this module evaluates.
pub const PROJECTOR_TYPE: &str = "inkling2v";

fn invalid<T>(why: impl Into<String>) -> Result<T> {
    Err(VisionError::Invalid(why.into()))
}

/// The numbers the file gives the graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Hparams {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub patch: usize,
    pub merge: usize,
    pub eps: f32,
    /// The width of an output row.
    pub proj_dim: usize,
    /// The learned position table is `pos_side x pos_side`.
    pub pos_side: usize,
    pub rope_theta: f32,
}

impl Hparams {
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }
}

/// `y = W x + b` with `W` of `rows` by `cols`, row after row.
struct Linear {
    rows: usize,
    cols: usize,
    w: Vec<f32>,
    b: Option<Vec<f32>>,
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Block {
    ln1: Norm,
    /// Q, K and V stacked: `3 * n_embd` rows.
    qkv: Linear,
    out: Linear,
    ls1: Vec<f32>,
    ln2: Norm,
    up: Linear,
    down: Linear,
    ls2: Vec<f32>,
}

/// A loaded projector. Shared freely: embedding keeps no state.
pub struct Projector {
    pub hp: Hparams,
    weights: Held,
    /// The most rows an image gives: [`MAX_TOKENS`], or fewer where
    /// `LLISP_IMAGE_TOKENS` asks for it when the projector loads.
    max_tokens: usize,
}

/// Where the projector's weights are, and so where it runs.
// One of these exists per projector, so its size does not matter.
#[allow(clippy::large_enum_variant)]
enum Held {
    Host(Host),
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Device(super::device::Device),
}

/// The weights expanded to f32, for the processor.
struct Host {
    patch: Linear,
    /// `pos_side * pos_side` rows of `n_embd`, x fastest.
    pos: Vec<f32>,
    /// The class token with its position vector added.
    class: Vec<f32>,
    pre_ln: Norm,
    blocks: Vec<Block>,
    mm1: Linear,
    mm2: Linear,
}

impl std::fmt::Debug for Projector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Projector").field("hp", &self.hp).finish()
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, usize::from)
}

/// `task(i)` for every `i` below `count`, spread over the cores (workers
/// take the next index as they finish, so slower cores take fewer), the
/// results in order.
fn parallel<T: Send>(count: usize, task: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let workers = threads().min(count);
    if workers <= 1 {
        return (0..count).map(task).collect();
    }
    let next = AtomicUsize::new(0);
    let done: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            return done;
                        }
                        done.push((i, task(i)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for (i, value) in done.into_iter().flatten() {
        slots[i] = Some(value);
    }
    slots
        .into_iter()
        .map(|v| v.expect("every task ran"))
        .collect()
}

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// Adds the 16 dot products of four rows of `a` with four rows of `b`
/// (each `k` long) to `acc`.
#[inline(always)]
fn dot4x4(a: [&[f32]; 4], b: [&[f32]; 4], k: usize, acc: &mut [[f32; 4]; 4]) {
    let n = k / 4;
    let a4 = a.map(|row| &row.as_chunks::<4>().0[..n]);
    let b4 = b.map(|row| &row.as_chunks::<4>().0[..n]);
    let mut lanes = [[[0.0f32; 4]; 4]; 4];
    for c in 0..n {
        let av = [a4[0][c], a4[1][c], a4[2][c], a4[3][c]];
        let bv = [b4[0][c], b4[1][c], b4[2][c], b4[3][c]];
        for i in 0..4 {
            for j in 0..4 {
                for l in 0..4 {
                    lanes[i][j][l] = fma(av[i][l], bv[j][l], lanes[i][j][l]);
                }
            }
        }
    }
    for i in 0..4 {
        for j in 0..4 {
            let l = lanes[i][j];
            let mut sum = (l[0] + l[1]) + (l[2] + l[3]);
            for t in n * 4..k {
                sum = fma(a[i][t], b[j][t], sum);
            }
            acc[i][j] += sum;
        }
    }
}

/// The depth of one pass over `k`, so that a block of `a` stays in the
/// first-level cache.
const K_BLOCK: usize = 256;

/// `out[i * m + j] = dot(a[i], b[j])`, for `n` rows of `a` and `m` rows of
/// `b`, each `k` values. One thread.
fn gemm_nt(a: &[f32], n: usize, b: &[f32], m: usize, k: usize, out: &mut [f32]) {
    debug_assert!(a.len() >= n * k && b.len() >= m * k && out.len() >= n * m);
    if n == 0 || m == 0 {
        return;
    }
    out[..n * m].fill(0.0);
    for k0 in (0..k).step_by(K_BLOCK) {
        let kk = K_BLOCK.min(k - k0);
        for j0 in (0..m).step_by(4) {
            let bj = [0, 1, 2, 3].map(|d| {
                let j = (j0 + d).min(m - 1);
                &b[j * k + k0..j * k + k0 + kk]
            });
            for i0 in (0..n).step_by(4) {
                let ai = [0, 1, 2, 3].map(|d| {
                    let i = (i0 + d).min(n - 1);
                    &a[i * k + k0..i * k + k0 + kk]
                });
                let mut acc = [[0.0f32; 4]; 4];
                dot4x4(ai, bj, kk, &mut acc);
                for (di, row) in acc.iter().enumerate().take(n - i0) {
                    let at = (i0 + di) * m + j0;
                    let take = (m - j0).min(4);
                    for (o, v) in out[at..at + take].iter_mut().zip(row) {
                        *o += v;
                    }
                }
            }
        }
    }
}

/// `1 - erf(z)` for `z >= 0`, within 1.2e-7 of it relative to the value
/// (Numerical Recipes' Chebyshev fit), in f64.
fn erfc(z: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    t * poly.exp()
}

/// `0.5 x (1 + erf(x / sqrt 2))`, the exact GELU.
pub(super) fn gelu_erf(x: f32) -> f32 {
    let x = f64::from(x);
    let z = x * std::f64::consts::FRAC_1_SQRT_2;
    let one_plus_erf = if z >= 0.0 { 2.0 - erfc(z) } else { erfc(-z) };
    (0.5 * x * one_plus_erf) as f32
}

/// `erf`, for the tests.
#[cfg(test)]
pub(super) fn erf(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 - erfc(x)
    } else {
        erfc(-x) - 1.0
    }
}

impl Linear {
    /// `x W^T + b` for `n` rows of `x`, then GELU when `gelu`.
    fn forward(&self, x: &[f32], n: usize, gelu: bool) -> Vec<f32> {
        const ROWS: usize = 64;
        const COLS: usize = 128;
        let (k, m) = (self.cols, self.rows);
        assert_eq!(x.len(), n * k);
        let (row_blocks, col_blocks) = (n.div_ceil(ROWS), m.div_ceil(COLS));
        let blocks = parallel(row_blocks * col_blocks, |t| {
            let (r0, c0) = (t / col_blocks * ROWS, t % col_blocks * COLS);
            let (rn, cn) = (ROWS.min(n - r0), COLS.min(m - c0));
            let mut out = vec![0.0f32; rn * cn];
            gemm_nt(
                &x[r0 * k..(r0 + rn) * k],
                rn,
                &self.w[c0 * k..(c0 + cn) * k],
                cn,
                k,
                &mut out,
            );
            for row in out.chunks_exact_mut(cn) {
                if let Some(b) = &self.b {
                    for (v, b) in row.iter_mut().zip(&b[c0..c0 + cn]) {
                        *v += b;
                    }
                }
                if gelu {
                    for v in row.iter_mut() {
                        *v = gelu_erf(*v);
                    }
                }
            }
            out
        });
        let mut y = vec![0.0f32; n * m];
        for (t, block) in blocks.into_iter().enumerate() {
            let (r0, c0) = (t / col_blocks * ROWS, t % col_blocks * COLS);
            let cn = COLS.min(m - c0);
            for (i, row) in block.chunks_exact(cn).enumerate() {
                y[(r0 + i) * m + c0..(r0 + i) * m + c0 + cn].copy_from_slice(row);
            }
        }
        y
    }
}

impl Norm {
    /// LayerNorm of each `width`-value row, as `ggml_norm` computes it
    /// (sums in f64), then the gain and bias.
    fn apply(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let width = self.w.len();
        let rows = x.len() / width;
        const CHUNK: usize = 64;
        let parts = parallel(rows.div_ceil(CHUNK), |c| {
            let span = &x[c * CHUNK * width..((c + 1) * CHUNK).min(rows) * width];
            let mut out = Vec::with_capacity(span.len());
            for row in span.chunks_exact(width) {
                let sum: f64 = row.iter().map(|&v| f64::from(v)).sum();
                let mean = (sum / width as f64) as f32;
                let start = out.len();
                let mut sum2 = 0.0f64;
                for &v in row {
                    let d = v - mean;
                    out.push(d);
                    sum2 += f64::from(d * d);
                }
                let variance = (sum2 / width as f64) as f32;
                let scale = 1.0 / (variance + eps).sqrt();
                for (i, v) in out[start..].iter_mut().enumerate() {
                    *v = (*v * scale) * self.w[i] + self.b[i];
                }
            }
            out
        });
        parts.concat()
    }
}

/// The rotations of the 2D RoPE for every position: for each, the cosines
/// and sines of the `x` (first half of a head) and `y` (second half)
/// angles, `half / 2` frequencies each.
pub(super) struct Rope {
    pairs: usize,
    /// Per position: `[cos_x, sin_x, cos_y, sin_y]`, `pairs` each.
    pub(super) table: Vec<f32>,
}

impl Rope {
    /// Positions as the reference numbers them: 0 for the class token,
    /// then `(x + 1, y + 1)` for each patch, x fastest.
    pub(super) fn new(pw: usize, ph: usize, head_dim: usize, theta_base: f32) -> Rope {
        let pairs = head_dim / 4;
        let n_dims = (head_dim / 2) as f32;
        let theta_scale = theta_base.powf(-2.0 / n_dims);
        let mut table = Vec::with_capacity((pw * ph + 1) * 4 * pairs);
        let mut push = |px: usize, py: usize| {
            for p in [px, py] {
                let mut theta = p as f32;
                let mut cs = Vec::with_capacity(2 * pairs);
                for _ in 0..pairs {
                    cs.push((theta.cos(), theta.sin()));
                    theta *= theta_scale;
                }
                table.extend(cs.iter().map(|c| c.0));
                table.extend(cs.iter().map(|c| c.1));
            }
        };
        push(0, 0);
        for y in 0..ph {
            for x in 0..pw {
                push(x + 1, y + 1);
            }
        }
        Rope { pairs, table }
    }

    /// Rotates one head vector at position `s`, in place: adjacent pairs,
    /// the first half by the `x` angles, the second by the `y` ones.
    fn apply(&self, s: usize, v: &mut [f32]) {
        let p = self.pairs;
        let t = &self.table[s * 4 * p..(s + 1) * 4 * p];
        for half in 0..2 {
            let (cos, sin) = (
                &t[half * 2 * p..half * 2 * p + p],
                &t[half * 2 * p + p..(half + 1) * 2 * p],
            );
            let base = half * 2 * p;
            for i in 0..p {
                let (x0, x1) = (v[base + 2 * i], v[base + 2 * i + 1]);
                v[base + 2 * i] = x0 * cos[i] - x1 * sin[i];
                v[base + 2 * i + 1] = x0 * sin[i] + x1 * cos[i];
            }
        }
    }
}

/// The learned `side x side` position table resized to `pw x ph` with
/// plain bilinear interpolation, half-pixel centres, as
/// `ggml_interpolate(..., GGML_SCALE_MODE_BILINEAR)` computes it.
pub(super) fn resize_positions(
    table: &[f32],
    side: usize,
    width: usize,
    pw: usize,
    ph: usize,
) -> Vec<f32> {
    if pw == side && ph == side {
        return table.to_vec();
    }
    let (sf_x, sf_y) = (pw as f32 / side as f32, ph as f32 / side as f32);
    let last = side as i64 - 1;
    let axis = |o: usize, sf: f32| {
        let f = (o as f32 + 0.5) / sf - 0.5;
        let i0 = f.floor() as i64;
        let (a, b) = (i0.clamp(0, last), (i0 + 1).clamp(0, last));
        let d = (f - a as f32).clamp(0.0, 1.0);
        (a as usize, b as usize, d)
    };
    let mut out = vec![0.0f32; pw * ph * width];
    for oy in 0..ph {
        let (y0, y1, dy) = axis(oy, sf_y);
        for ox in 0..pw {
            let (x0, x1, dx) = axis(ox, sf_x);
            let row =
                |y: usize, x: usize| &table[(y * side + x) * width..(y * side + x + 1) * width];
            let (a, b, c, d) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
            let o = &mut out[(oy * pw + ox) * width..(oy * pw + ox + 1) * width];
            for e in 0..width {
                o[e] = a[e] * (1.0 - dx) * (1.0 - dy)
                    + b[e] * dx * (1.0 - dy)
                    + c[e] * (1.0 - dx) * dy
                    + d[e] * dx * dy;
            }
        }
    }
    out
}

/// Reads tensors out of the file.
pub(super) struct Loader<'a> {
    pub(super) gguf: &'a Gguf,
}

impl Loader<'_> {
    pub(super) fn info(&self, name: &str) -> Result<&TensorInfo> {
        match self.gguf.tensor(name) {
            Some(info) => Ok(info),
            None => invalid(format!("tensor `{name}` is missing")),
        }
    }

    /// The bytes of a tensor whose ggml dimensions are `dims`, as the file
    /// stores them, and their format.
    pub(super) fn raw(&self, name: &str, dims: &[usize]) -> Result<(Format, Vec<u8>)> {
        let info = self.info(name)?;
        let want: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        if info.dims != want {
            return invalid(format!(
                "tensor `{name}` is {:?}, expected {want:?}",
                info.dims
            ));
        }
        let Some(format) = Format::from_ggml(info.kind.number) else {
            return invalid(format!(
                "tensor `{name}` has type {}, which this runtime cannot decode",
                info.kind.name
            ));
        };
        let len: usize = dims.iter().product();
        if !len.is_multiple_of(format.block_values()) {
            return invalid(format!("tensor `{name}` is not whole blocks"));
        }
        let bytes = self.gguf.read(info)?;
        let blocks = len / format.block_values();
        if bytes.len() != blocks * format.block_bytes() {
            return invalid(format!("tensor `{name}` has {} bytes", bytes.len()));
        }
        Ok((format, bytes))
    }

    /// Every value of a tensor whose ggml dimensions are `dims`, expanded
    /// to f32.
    pub(super) fn floats(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let (format, bytes) = self.raw(name, dims)?;
        let len: usize = dims.iter().product();
        let blocks = len / format.block_values();
        let mut out = vec![0.0f32; len];
        let per = blocks.div_ceil(threads()).max(1);
        std::thread::scope(|scope| {
            let chunks = out.chunks_mut(per * format.block_values());
            for (chunk, values) in chunks.enumerate() {
                let from = chunk * per * format.block_bytes();
                let to = from + values.len() / format.block_values() * format.block_bytes();
                let bytes = &bytes[from..to];
                scope.spawn(move || quant::dequantize_blocks(format, bytes, values));
            }
        });
        Ok(out)
    }

    fn linear(&self, name: &str, cols: usize, rows: usize, bias: bool) -> Result<Linear> {
        let w = self.floats(&format!("{name}.weight"), &[cols, rows])?;
        let bias_name = format!("{name}.bias");
        let b = if bias {
            Some(self.floats(&bias_name, &[rows])?)
        } else {
            if self.gguf.tensor(&bias_name).is_some() {
                return invalid(format!("tensor `{bias_name}` is not one this graph uses"));
            }
            None
        };
        Ok(Linear { rows, cols, w, b })
    }

    fn norm(&self, name: &str, width: usize) -> Result<Norm> {
        Ok(Norm {
            w: self.floats(&format!("{name}.weight"), &[width])?,
            b: self.floats(&format!("{name}.bias"), &[width])?,
        })
    }
}

/// The numbers of the file at `gguf`, checked to be a projector this
/// runtime evaluates.
fn read_hparams(gguf: &Gguf) -> Result<Hparams> {
    let arch = gguf.string("general.architecture").unwrap_or_default();
    if arch != "clip" {
        return invalid(format!("architecture `{arch}` is not `clip`"));
    }
    let kind = gguf
        .string("clip.projector_type")
        .or_else(|| gguf.string("clip.vision.projector_type"))
        .unwrap_or_default();
    if kind != PROJECTOR_TYPE {
        return invalid(format!("projector type `{kind}` is not `{PROJECTOR_TYPE}`"));
    }
    let int = |key: &str| -> Result<usize> {
        match gguf.integer(&format!("clip.vision.{key}")) {
            Some(value) => Ok(value as usize),
            None => invalid(format!("`clip.vision.{key}` is missing")),
        }
    };
    let eps = gguf
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(|v| v.as_f64())
        .map_or(1e-5, |v| v as f32);
    let loader = Loader { gguf };
    let pos_info = loader.info("v.position_embd.weight")?;
    let n_pos = pos_info.dim(1) as usize;
    let pos_side = (n_pos as f64).sqrt() as usize;
    let hp = Hparams {
        n_embd: int("embedding_length")?,
        n_head: int("attention.head_count")?,
        n_layer: int("block_count")?,
        n_ff: int("feed_forward_length")?,
        patch: int("patch_size")?,
        merge: int("spatial_merge_size")?,
        eps,
        proj_dim: int("projection_dim")?,
        pos_side,
        rope_theta: 10000.0,
    };
    if hp.patch * hp.merge != ALIGN
        || hp.merge != 2
        || pos_side * pos_side != n_pos
        || hp.n_head == 0
        || !hp.n_embd.is_multiple_of(hp.n_head)
        || !hp.head_dim().is_multiple_of(4)
    {
        return invalid("the file's dimensions are not ones this runtime evaluates");
    }
    let unused = [
        "v.post_ln.weight",
        "v.patch_embd.bias",
        "mm.1.bias",
        "mm.2.bias",
    ];
    if unused.iter().any(|name| gguf.tensor(name).is_some()) {
        return invalid("the file has tensors this graph does not use");
    }
    Ok(hp)
}

/// The class token with its position vector added.
pub(super) fn class_token(loader: &Loader, e: usize) -> Result<Vec<f32>> {
    let mut class = loader.floats("v.class_embd", &[e])?;
    for (c, pe) in class
        .iter_mut()
        .zip(loader.floats("v.class_position_embd.weight", &[e])?)
    {
        *c += pe;
    }
    Ok(class)
}

/// The pixels of each 20x20 patch (`p` a side) of planar `[3][h][w]`
/// pixels, patch after patch with x fastest: channel, then row, then
/// column within a patch, as the convolution's weights are laid out.
pub(super) fn patch_columns(planes: &[f32], w: usize, h: usize, p: usize, cols: &mut [f32]) {
    let (gw, gh) = (w / p, h / p);
    let k = 3 * p * p;
    for py in 0..gh {
        for px in 0..gw {
            let out = &mut cols[(py * gw + px) * k..(py * gw + px + 1) * k];
            for c in 0..3 {
                for ky in 0..p {
                    let from = c * w * h + (py * p + ky) * w + px * p;
                    out[(c * p + ky) * p..(c * p + ky + 1) * p]
                        .copy_from_slice(&planes[from..from + p]);
                }
            }
        }
    }
}

impl Projector {
    /// Loads the projector from an mmproj GGUF file, onto the device when
    /// there is one that takes the file's formats, unless `LLISP_CPU` is
    /// set; on the processor otherwise.
    pub fn load(path: &Path) -> Result<Projector> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if std::env::var_os("LLISP_CPU").is_none() {
            let max_tokens = super::max_tokens_from_env()?.unwrap_or(MAX_TOKENS);
            let gguf = Gguf::open(path)?;
            let hp = read_hparams(&gguf)?;
            if let Some(device) = super::device::Device::load(&Loader { gguf: &gguf }, &hp)? {
                return Ok(Projector {
                    hp,
                    weights: Held::Device(device),
                    max_tokens,
                });
            }
        }
        Projector::load_cpu(path)
    }

    /// Loads the projector onto the processor, whatever devices there are.
    pub fn load_cpu(path: &Path) -> Result<Projector> {
        let max_tokens = super::max_tokens_from_env()?.unwrap_or(MAX_TOKENS);
        let gguf = Gguf::open(path)?;
        let hp = read_hparams(&gguf)?;
        let host = Host::load(&Loader { gguf: &gguf }, &hp)?;
        Ok(Projector {
            hp,
            weights: Held::Host(host),
            max_tokens,
        })
    }

    /// The most rows an image gives.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Whether embedding runs on the device.
    pub fn on_device(&self) -> bool {
        !matches!(self.weights, Held::Host(_))
    }

    /// Embeds `width x height` RGB pixels (three bytes each, row after
    /// row): the rows the language model reads in the image's place.
    pub fn embed_rgb(&self, width: usize, height: usize, rgb8: &[u8]) -> Result<Embeddings> {
        let (pw, ph, planes) = preprocess_within(width, height, rgb8, self.max_tokens)?;
        self.embed_planes(pw, ph, &planes)
    }

    /// The graph on preprocessed pixels: planar, `[3][h][w]`, both sides
    /// multiples of [`ALIGN`].
    pub(super) fn embed_planes(&self, w: usize, h: usize, planes: &[f32]) -> Result<Embeddings> {
        match &self.weights {
            Held::Host(host) => Ok(host.embed(&self.hp, w, h, planes)),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Held::Device(device) => device.embed(&self.hp, w, h, planes, None),
        }
    }

    /// The device path's weights, for the device tests.
    #[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
    pub(super) fn device(&self) -> Option<&super::device::Device> {
        match &self.weights {
            Held::Device(device) => Some(device),
            Held::Host(_) => None,
        }
    }
}

impl Host {
    fn load(loader: &Loader, hp: &Hparams) -> Result<Host> {
        let e = hp.n_embd;
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for i in 0..hp.n_layer {
            let name = |part: &str| format!("v.blk.{i}.{part}");
            let (q, k, v) = (
                loader.linear(&name("attn_q"), e, e, true)?,
                loader.linear(&name("attn_k"), e, e, true)?,
                loader.linear(&name("attn_v"), e, e, true)?,
            );
            let mut w = q.w;
            w.extend_from_slice(&k.w);
            w.extend_from_slice(&v.w);
            let mut b = q.b.unwrap_or_default();
            b.extend(k.b.unwrap_or_default());
            b.extend(v.b.unwrap_or_default());
            blocks.push(Block {
                ln1: loader.norm(&name("ln1"), e)?,
                qkv: Linear {
                    rows: 3 * e,
                    cols: e,
                    w,
                    b: Some(b),
                },
                out: loader.linear(&name("attn_out"), e, e, true)?,
                ls1: loader.floats(&name("ls1.weight"), &[e])?,
                ln2: loader.norm(&name("ln2"), e)?,
                up: loader.linear(&name("ffn_up"), e, hp.n_ff, true)?,
                down: loader.linear(&name("ffn_down"), hp.n_ff, e, true)?,
                ls2: loader.floats(&name("ls2.weight"), &[e])?,
            });
        }
        let p = hp.patch;
        let merged = e * hp.merge * hp.merge;
        let n_pos = hp.pos_side * hp.pos_side;
        Ok(Host {
            patch: Linear {
                rows: e,
                cols: 3 * p * p,
                w: loader.floats("v.patch_embd.weight", &[p, p, 3, e])?,
                b: None,
            },
            pos: loader.floats("v.position_embd.weight", &[e, n_pos])?,
            class: class_token(loader, e)?,
            pre_ln: loader.norm("v.pre_ln", e)?,
            blocks,
            mm1: loader.linear("mm.1", merged, merged, false)?,
            mm2: loader.linear("mm.2", merged, hp.proj_dim, false)?,
        })
    }

    /// The graph on preprocessed pixels, as [`Projector::embed_planes`].
    fn embed(&self, hp: &Hparams, w: usize, h: usize, planes: &[f32]) -> Embeddings {
        let (e, p) = (hp.n_embd, hp.patch);
        let (gw, gh) = (w / p, h / p);
        let n_patches = gw * gh;
        let n = n_patches + 1;

        // Patch embedding: a 20x20 stride-20 convolution as a product.
        let mut cols = vec![0.0f32; n_patches * 3 * p * p];
        patch_columns(planes, w, h, p, &mut cols);
        let patches = self.patch.forward(&cols, n_patches, false);
        drop(cols);
        let pos = resize_positions(&self.pos, hp.pos_side, e, gw, gh);
        let mut x = Vec::with_capacity(n * e);
        x.extend_from_slice(&self.class);
        x.extend(patches.iter().zip(&pos).map(|(a, b)| a + b));
        drop((patches, pos));

        let rope = Rope::new(gw, gh, hp.head_dim(), hp.rope_theta);
        let mut h_ = self.pre_ln.apply(&x, hp.eps);
        drop(x);
        for block in &self.blocks {
            let cur = block.ln1.apply(&h_, hp.eps);
            let qkv = block.qkv.forward(&cur, n, false);
            let attn = attention(hp, &qkv, n, &rope);
            drop(qkv);
            let a = block.out.forward(&attn, n, false);
            for (i, (hv, av)) in h_.iter_mut().zip(&a).enumerate() {
                *hv += av * block.ls1[i % e];
            }
            let cur = block.ln2.apply(&h_, hp.eps);
            let up = block.up.forward(&cur, n, true);
            let f = block.down.forward(&up, n, false);
            for (i, (hv, fv)) in h_.iter_mut().zip(&f).enumerate() {
                *hv += fv * block.ls2[i % e];
            }
        }

        // Drop the class token; each 2x2 group of patches becomes one row:
        // top-left, top-right, bottom-left, bottom-right.
        let z = &h_[e..];
        let (mw, mh) = (gw / 2, gh / 2);
        let rows = mw * mh;
        let mut merged = Vec::with_capacity(rows * 4 * e);
        for my in 0..mh {
            for mx in 0..mw {
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let q = (2 * my + dy) * gw + 2 * mx + dx;
                    merged.extend_from_slice(&z[q * e..(q + 1) * e]);
                }
            }
        }
        let hidden = self.mm1.forward(&merged, rows, true);
        let data = self.mm2.forward(&hidden, rows, false);
        Embeddings {
            rows,
            width: hp.proj_dim,
            data,
        }
    }
}

/// Full (unmasked) multi-head attention over all `n` positions, with
/// the 2D rotation on queries and keys. `qkv` holds each position's
/// Q, K and V; the result is each position's heads side by side.
fn attention(hp: &Hparams, qkv: &[f32], n: usize, rope: &Rope) -> Vec<f32> {
    let (e, heads) = (hp.n_embd, hp.n_head);
    let d = hp.head_dim();
    let scale = 1.0 / (d as f32).sqrt();
    // Per head: Q and K as `n x d`, rotated; V transposed, `d x n`.
    let per_head = parallel(heads, |hd| {
        let mut q = vec![0.0f32; n * d];
        let mut k = vec![0.0f32; n * d];
        let mut vt = vec![0.0f32; d * n];
        for s in 0..n {
            let row = &qkv[s * 3 * e..(s + 1) * 3 * e];
            let qs = &mut q[s * d..(s + 1) * d];
            qs.copy_from_slice(&row[hd * d..(hd + 1) * d]);
            rope.apply(s, qs);
            let ks = &mut k[s * d..(s + 1) * d];
            ks.copy_from_slice(&row[e + hd * d..e + (hd + 1) * d]);
            rope.apply(s, ks);
            for (i, &v) in row[2 * e + hd * d..2 * e + (hd + 1) * d].iter().enumerate() {
                vt[i * n + s] = v;
            }
        }
        (q, k, vt)
    });
    const QUERIES: usize = 32;
    let q_blocks = n.div_ceil(QUERIES);
    let outs = parallel(heads * q_blocks, |t| {
        let (hd, qb) = (t / q_blocks, t % q_blocks);
        let (q, k, vt) = &per_head[hd];
        let q0 = qb * QUERIES;
        let qn = QUERIES.min(n - q0);
        let mut scores = vec![0.0f32; qn * n];
        gemm_nt(&q[q0 * d..(q0 + qn) * d], qn, k, n, d, &mut scores);
        for row in scores.chunks_exact_mut(n) {
            let mut max = f32::NEG_INFINITY;
            for v in row.iter_mut() {
                *v *= scale;
                max = max.max(*v);
            }
            let mut sum = 0.0f64;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                sum += f64::from(*v);
            }
            let inv = (1.0 / sum) as f32;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        let mut out = vec![0.0f32; qn * d];
        gemm_nt(&scores, qn, vt, d, n, &mut out);
        out
    });
    let mut y = vec![0.0f32; n * e];
    for (t, out) in outs.into_iter().enumerate() {
        let (hd, qb) = (t / q_blocks, t % q_blocks);
        for (i, row) in out.chunks_exact(d).enumerate() {
            let s = qb * QUERIES + i;
            y[s * e + hd * d..s * e + (hd + 1) * d].copy_from_slice(row);
        }
    }
    y
}
