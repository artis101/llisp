//! The encoder on the device: the graph of `vit.rs`, step for step, in
//! Metal kernels.
//!
//! The weight matrices stay in the file's own formats, copied once into
//! device memory, and every product with one is a tiled product
//! (`mm.metal`) over all of an image's positions at once. The small
//! vectors (norm gains and biases, the products' biases, the LayerScale
//! factors) are expanded to f32 in one buffer of constants. The steps
//! between the products are the kernels of `vit.metal`.
//!
//! Attention is products too. Per head, the scores are the keys (as a
//! matrix of `n_pad` rows of `d`) times each query, and the output the
//! values (transposed: `d` rows of `n_pad`) times each query's
//! probabilities; all the heads go in one dispatch, as the experts of an
//! expert product, one head to an expert. The scores of a block of
//! queries for every head are held at once, as many queries to a block as
//! fit in a budget of floats.
//!
//! An image is one command buffer from the patches to the output rows,
//! and one per block for images of more than [`SPLIT_POSITIONS`]
//! positions. What is not bit for bit the processor's: sums are added in
//! another order and in single precision, and the GELU's erf is
//! evaluated in single precision.

use std::time::{Duration, Instant};

use llisp_engine::EngineError;

use super::{
    Embeddings, Result, VisionError,
    vit::{Hparams, Loader, Rope, class_token, patch_columns, resize_positions},
};
use crate::{
    gpu::{Batch, Bound, Chosen, Floats, Gpu, Grid, Shape, TILE_PAIRS, Weights},
    quant::Format,
};

/// What a kernel is given for a constant that is not there.
const NONE: u32 = u32::MAX;

/// Threads of the kernels that spread one row over a threadgroup.
const ROW_THREADS: usize = 256;

/// The most floats of attention scores held at once: 128 MiB.
pub(super) const SCORE_FLOATS: usize = 32 << 20;

/// Images of more positions than this are run a block at a time, so that
/// no one command buffer runs for long.
const SPLIT_POSITIONS: usize = 4096;

fn device_error(error: EngineError) -> VisionError {
    VisionError::Device(error.to_string())
}

/// An offset, or a count, as a kernel parameter.
fn word(value: usize) -> u32 {
    u32::try_from(value).expect("the working memory is under 4G floats")
}

/// A weight matrix as the file stores it: `rows` rows of `cols`.
struct Matrix {
    format: Format,
    weights: Weights,
    rows: usize,
    cols: usize,
}

/// One block's matrices, and its constants as offsets into `c`.
struct Layer {
    /// Gain and bias.
    ln1: (usize, usize),
    q: Matrix,
    k: Matrix,
    v: Matrix,
    /// The Q, K and V biases, one after another.
    qkv_bias: usize,
    out: Matrix,
    out_bias: usize,
    ls1: usize,
    ln2: (usize, usize),
    up: Matrix,
    up_bias: usize,
    down: Matrix,
    down_bias: usize,
    ls2: usize,
}

/// The projector's weights on the device.
pub(super) struct Device {
    gpu: Gpu,
    /// The small constants, f32.
    c: Floats,
    patch: Matrix,
    /// The learned position table, resized for each image on the
    /// processor.
    pos: Vec<f32>,
    /// The class token with its position vector added.
    class: Vec<f32>,
    pre_ln: (usize, usize),
    layers: Vec<Layer>,
    mm1: Matrix,
    mm2: Matrix,
    /// Where `n_head` ones are in `c`: the attention products' factor for
    /// each head.
    ones: usize,
}

/// Collects the small constants, each at the offset it is pushed at.
#[derive(Default)]
struct Constants(Vec<f32>);

impl Constants {
    fn push(&mut self, values: &[f32]) -> usize {
        let at = self.0.len();
        self.0.extend_from_slice(values);
        at
    }
}

/// The weight matrices the graph reads: name, then ggml dimensions.
fn matrix_names(hp: &Hparams) -> Vec<(String, Vec<usize>)> {
    let (e, p) = (hp.n_embd, hp.patch);
    let merged = e * hp.merge * hp.merge;
    let mut names = vec![
        ("v.patch_embd.weight".to_string(), vec![p, p, 3, e]),
        ("mm.1.weight".to_string(), vec![merged, merged]),
        ("mm.2.weight".to_string(), vec![merged, hp.proj_dim]),
    ];
    for i in 0..hp.n_layer {
        for (part, cols, rows) in [
            ("attn_q", e, e),
            ("attn_k", e, e),
            ("attn_v", e, e),
            ("attn_out", e, e),
            ("ffn_up", e, hp.n_ff),
            ("ffn_down", hp.n_ff, e),
        ] {
            names.push((format!("v.blk.{i}.{part}.weight"), vec![cols, rows]));
        }
    }
    names
}

impl Device {
    /// The projector's weights on the device, or `None` when there is no
    /// device or it cannot take one of the file's matrices in its format.
    pub(super) fn load(loader: &Loader, hp: &Hparams) -> Result<Option<Device>> {
        let Ok(gpu) = Gpu::new() else {
            return Ok(None);
        };
        for (name, dims) in matrix_names(hp) {
            let info = loader.info(&name)?;
            let format = Format::from_ggml(info.kind.number);
            let whole = format.is_some_and(|f| dims[0] % f.block_values() == 0);
            if !format.is_some_and(|f| gpu.tiles(f)) || !whole {
                return Ok(None);
            }
        }
        let matrix = |name: &str, dims: &[usize]| -> Result<Matrix> {
            let (format, bytes) = loader.raw(name, dims)?;
            let weights = gpu.weights_from(&bytes).map_err(device_error)?;
            let cols = dims[..dims.len() - 1].iter().product();
            Ok(Matrix {
                format,
                weights,
                rows: dims[dims.len() - 1],
                cols,
            })
        };
        let mut c = Constants::default();
        let mut vector =
            |name: &str, len: usize| -> Result<usize> { Ok(c.push(&loader.floats(name, &[len])?)) };
        let (e, p) = (hp.n_embd, hp.patch);
        let mut layers = Vec::with_capacity(hp.n_layer);
        for i in 0..hp.n_layer {
            let name = |part: &str| format!("v.blk.{i}.{part}");
            let ln1 = (
                vector(&name("ln1.weight"), e)?,
                vector(&name("ln1.bias"), e)?,
            );
            let qkv_bias = vector(&name("attn_q.bias"), e)?;
            vector(&name("attn_k.bias"), e)?;
            vector(&name("attn_v.bias"), e)?;
            layers.push(Layer {
                ln1,
                q: matrix(&name("attn_q.weight"), &[e, e])?,
                k: matrix(&name("attn_k.weight"), &[e, e])?,
                v: matrix(&name("attn_v.weight"), &[e, e])?,
                qkv_bias,
                out: matrix(&name("attn_out.weight"), &[e, e])?,
                out_bias: vector(&name("attn_out.bias"), e)?,
                ls1: vector(&name("ls1.weight"), e)?,
                ln2: (
                    vector(&name("ln2.weight"), e)?,
                    vector(&name("ln2.bias"), e)?,
                ),
                up: matrix(&name("ffn_up.weight"), &[e, hp.n_ff])?,
                up_bias: vector(&name("ffn_up.bias"), hp.n_ff)?,
                down: matrix(&name("ffn_down.weight"), &[hp.n_ff, e])?,
                down_bias: vector(&name("ffn_down.bias"), e)?,
                ls2: vector(&name("ls2.weight"), e)?,
            });
        }
        let pre_ln = (vector("v.pre_ln.weight", e)?, vector("v.pre_ln.bias", e)?);
        let ones = c.push(&vec![1.0; hp.n_head]);
        let merged = e * hp.merge * hp.merge;
        let mut floats = gpu.floats(c.0.len()).map_err(device_error)?;
        floats.set(&c.0);
        let n_pos = hp.pos_side * hp.pos_side;
        Ok(Some(Device {
            patch: matrix("v.patch_embd.weight", &[p, p, 3, e])?,
            pos: loader.floats("v.position_embd.weight", &[e, n_pos])?,
            class: class_token(loader, e)?,
            pre_ln,
            layers,
            mm1: matrix("mm.1.weight", &[merged, merged])?,
            mm2: matrix("mm.2.weight", &[merged, hp.proj_dim])?,
            ones,
            c: floats,
            gpu,
        }))
    }
}

/// Where an image's intermediates live in the working memory, in floats.
struct Layout {
    /// Positions: the patches and the class token.
    n: usize,
    /// `n` rounded up to a whole number of the products' steps along a
    /// row, so that a row of probabilities or of transposed values is.
    n_pad: usize,
    /// Queries to a block of attention.
    block: usize,
    /// The residual stream.
    h: usize,
    /// Norms' outputs; attention's output; the merged rows.
    cur: usize,
    /// The encoder's input; the products' outputs before the residual
    /// add; the output rows.
    tmp: usize,
    /// The Q, K and V products; the feed-forward hidden values; the
    /// patches' pixels; the projector's hidden values.
    big: usize,
    q: usize,
    k: usize,
    vt: usize,
    rope: usize,
    scores: usize,
    len: usize,
}

impl Layout {
    fn new(hp: &Hparams, patches: usize, budget: usize) -> Layout {
        let (e, d, heads) = (hp.n_embd, hp.head_dim(), hp.n_head);
        let n = patches + 1;
        let n_pad = n.div_ceil(TILE_PAIRS) * TILE_PAIRS;
        let fit = budget / (heads * n_pad) / TILE_PAIRS * TILE_PAIRS;
        let block = fit.max(TILE_PAIRS).min(n);
        let rows = patches / (hp.merge * hp.merge);
        let mut len = 0;
        let mut take = |size: usize| {
            let at = len;
            len += size;
            at
        };
        let big = (3 * e).max(hp.n_ff) * n;
        let big = big.max(patches * 3 * hp.patch * hp.patch).max(rows * 4 * e);
        let layout = Layout {
            n,
            n_pad,
            block,
            h: take(n * e),
            cur: take(n * e),
            tmp: take((n * e).max(rows * hp.proj_dim)),
            big: take(big),
            q: take(n * e),
            k: take(heads * n_pad * d),
            vt: take(heads * d * n_pad),
            rope: take(n * d),
            scores: take(block * heads * n_pad),
            len: 0,
        };
        Layout { len, ..layout }
    }
}

/// The job table of attention's products for `count` queries and all
/// `heads`, at `at` in a buffer of uints: a job for each head and run of
/// [`TILE_PAIRS`] queries, with `query * heads + head` for each entry.
/// The table and how many jobs it has.
fn attention_jobs(count: usize, heads: usize, at: usize) -> (Vec<u32>, usize) {
    let runs = count.div_ceil(TILE_PAIRS);
    let jobs = heads * runs;
    let lists = at + 1 + 3 * jobs;
    let mut table = vec![word(jobs)];
    let mut entries = Vec::with_capacity(count * heads);
    for head in 0..heads {
        for run in 0..runs {
            let first = run * TILE_PAIRS;
            let len = TILE_PAIRS.min(count - first);
            table.extend([head, len, lists + entries.len()].map(word));
            entries.extend((first..first + len).map(|q| word(q * heads + head)));
        }
    }
    table.extend(entries);
    (table, jobs)
}

/// The job tables of attention's products for an image: one for a whole
/// block of queries, at the start of `ids`, and one for the last block.
struct Jobs {
    ids: Floats,
    blocks: usize,
    full: usize,
    last_at: usize,
    last_count: usize,
    last: usize,
}

impl Jobs {
    fn new(gpu: &Gpu, at: &Layout, heads: usize) -> Result<Jobs> {
        let blocks = at.n.div_ceil(at.block);
        let (mut table, full) = attention_jobs(at.block, heads, 0);
        let last_count = at.n - (blocks - 1) * at.block;
        let last_at = table.len();
        let (last_table, last) = attention_jobs(last_count, heads, last_at);
        table.extend(last_table);
        let mut ids = gpu.floats(table.len()).map_err(device_error)?;
        for (to, from) in ids.get_mut().iter_mut().zip(&table) {
            *to = f32::from_bits(*from);
        }
        Ok(Jobs {
            ids,
            blocks,
            full,
            last_at,
            last_count,
            last,
        })
    }

    /// Block `block` of `size` queries: its first query, how many it has,
    /// and its job table.
    fn block(&self, block: usize, size: usize) -> (usize, usize, (&Floats, usize, usize)) {
        if block + 1 < self.blocks {
            (block * size, size, (&self.ids, 0, self.full))
        } else {
            let table = (&self.ids, self.last_at, self.last);
            (block * size, self.last_count, table)
        }
    }
}

/// How long each kind of step took, when each is run on its own.
pub(super) type Profile = Vec<(&'static str, Duration)>;

/// The kernel runs of one image: one batch, or, with a profile, one batch
/// for each step, timed.
struct Steps<'g, 'p> {
    gpu: &'g Gpu,
    batch: Option<Batch<'g>>,
    profile: Option<&'p mut Profile>,
}

impl<'g> Steps<'g, '_> {
    fn step(
        &mut self,
        name: &'static str,
        run: impl FnOnce(&mut Batch<'g>) -> llisp_engine::Result<()>,
    ) -> Result<()> {
        let batch = self.batch.as_mut().expect("a batch is open");
        run(batch).map_err(device_error)?;
        if self.profile.is_some() {
            let start = Instant::now();
            self.flush()?;
            let took = start.elapsed();
            let profile = self.profile.as_deref_mut().expect("profiled");
            match profile.iter_mut().find(|(kind, _)| *kind == name) {
                Some((_, total)) => *total += took,
                None => profile.push((name, took)),
            }
        }
        Ok(())
    }

    /// Runs what is collected and opens the next batch.
    fn flush(&mut self) -> Result<()> {
        if let Some(batch) = self.batch.take() {
            batch.run().map_err(device_error)?;
        }
        self.batch = Some(self.gpu.batch().map_err(device_error)?);
        Ok(())
    }

    /// Runs what is collected.
    fn finish(mut self) -> Result<()> {
        match self.batch.take() {
            Some(batch) => batch.run().map_err(device_error),
            None => Ok(()),
        }
    }
}

/// A plain product over `batch` positions: inputs `cols` floats apart at
/// `x`, outputs `y_step` apart at `y`.
fn product(
    b: &mut Batch,
    w: &Matrix,
    m: &Floats,
    x: usize,
    y: usize,
    batch: usize,
    y_step: usize,
) -> llisp_engine::Result<()> {
    let shape = Shape {
        batch,
        x_step: w.cols,
        y_step,
        tiled: true,
        row_stride: 0,
        fan: (1, 0),
        chosen: None,
    };
    let weights: (&dyn Bound, usize) = (&w.weights, 0);
    b.products(
        w.format,
        weights,
        w.rows,
        w.cols,
        1.0,
        (m, x),
        (m, y),
        &shape,
    )
}

impl Device {
    /// Runs one kernel of `vit.metal` on the working memory `m`.
    fn kernel(&self, b: &mut Batch, m: &Floats, name: &'static str, params: &[u32], grid: Grid) {
        b.graph(name, m, &self.c, [None, None], params, grid, (1, 0));
    }

    #[allow(clippy::too_many_arguments)]
    fn norm(
        &self,
        b: &mut Batch,
        m: &Floats,
        hp: &Hparams,
        src: usize,
        dst: usize,
        rows: usize,
        ln: (usize, usize),
    ) {
        let params = [src, dst, hp.n_embd, ln.0, ln.1].map(word);
        let params = [&params[..], &[hp.eps.to_bits()]].concat();
        let grid = Grid::Wide {
            groups: rows,
            threads: ROW_THREADS,
        };
        self.kernel(b, m, "vit_norm", &params, grid);
    }

    /// `m[dst..] += (m[src..] + bias) * gain`, over `count` values in rows
    /// of `width`.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        b: &mut Batch,
        m: &Floats,
        dst: usize,
        src: usize,
        count: usize,
        width: usize,
        bias: u32,
        gain: u32,
    ) {
        let params = [word(dst), word(src), word(count), word(width), bias, gain];
        self.kernel(b, m, "vit_add", &params, Grid::Threads(count));
    }

    /// The bias, then GELU when `gelu`, in place on `count` values in rows
    /// of `width`.
    #[allow(clippy::too_many_arguments)]
    fn bias(
        &self,
        b: &mut Batch,
        m: &Floats,
        at: usize,
        count: usize,
        width: usize,
        bias: u32,
        gelu: bool,
    ) {
        let params = [word(at), word(count), word(width), bias, u32::from(gelu)];
        self.kernel(b, m, "vit_bias", &params, Grid::Threads(count));
    }

    /// Embeds preprocessed pixels, as [`super::Projector::embed_planes`].
    pub(super) fn embed(
        &self,
        hp: &Hparams,
        w: usize,
        h: usize,
        planes: &[f32],
        profile: Option<&mut Profile>,
    ) -> Result<Embeddings> {
        self.embed_with(hp, w, h, planes, SCORE_FLOATS, profile)
    }

    /// The same with at most `budget` floats of attention scores at once.
    pub(super) fn embed_with(
        &self,
        hp: &Hparams,
        w: usize,
        h: usize,
        planes: &[f32],
        budget: usize,
        profile: Option<&mut Profile>,
    ) -> Result<Embeddings> {
        let (e, p) = (hp.n_embd, hp.patch);
        let (gw, gh) = (w / p, h / p);
        let patches = gw * gh;
        let rows = patches / (hp.merge * hp.merge);
        let at = Layout::new(hp, patches, budget);
        let n = at.n;
        if u32::try_from(at.len).is_err() {
            return Err(VisionError::Image(format!(
                "{w}x{h} needs more working memory than the device path addresses"
            )));
        }
        let mut m = self.gpu.floats(at.len).map_err(device_error)?;
        self.fill(hp, &at, (gw, gh), planes, &mut m);
        let jobs = Jobs::new(&self.gpu, &at, hp.n_head)?;

        let mut steps = Steps {
            gpu: &self.gpu,
            batch: Some(self.gpu.batch().map_err(device_error)?),
            profile,
        };
        let m = &m;
        steps.step("patches", |b| {
            product(b, &self.patch, m, at.big, at.h + e, patches, e)?;
            self.add(b, m, at.tmp + e, at.h + e, patches * e, e, NONE, NONE);
            self.norm(b, m, hp, at.tmp, at.h, n, self.pre_ln);
            Ok(())
        })?;
        for layer in &self.layers {
            self.layer(&mut steps, m, hp, &at, &jobs, layer)?;
            if n > SPLIT_POSITIONS {
                steps.flush()?;
            }
        }
        steps.step("merge and projector", |b| {
            let count = rows * 4 * e;
            let params = [at.h, at.cur, gw, e, count].map(word);
            self.kernel(b, m, "vit_merge", &params, Grid::Threads(count));
            product(b, &self.mm1, m, at.cur, at.big, rows, 4 * e)?;
            self.bias(b, m, at.big, rows * 4 * e, 4 * e, NONE, true);
            product(b, &self.mm2, m, at.big, at.tmp, rows, hp.proj_dim)
        })?;
        steps.finish()?;
        let data = m.get()[at.tmp..at.tmp + rows * hp.proj_dim].to_vec();
        Ok(Embeddings {
            rows,
            width: hp.proj_dim,
            data,
        })
    }

    /// What the processor puts in the working memory before the run: the
    /// patches' pixels, the class token and the position table resized to
    /// the `grid` of patches (the encoder's input), and the rotations.
    fn fill(
        &self,
        hp: &Hparams,
        at: &Layout,
        grid: (usize, usize),
        planes: &[f32],
        m: &mut Floats,
    ) {
        let (e, p, d, n) = (hp.n_embd, hp.patch, hp.head_dim(), at.n);
        let (gw, gh) = grid;
        let memory = m.get_mut();
        patch_columns(planes, gw * p, gh * p, p, &mut memory[at.big..]);
        memory[at.tmp..at.tmp + e].copy_from_slice(&self.class);
        let pos = resize_positions(&self.pos, hp.pos_side, e, gw, gh);
        memory[at.tmp + e..at.tmp + n * e].copy_from_slice(&pos);
        let rope = Rope::new(gw, gh, d, hp.rope_theta);
        memory[at.rope..at.rope + n * d].copy_from_slice(&rope.table);
    }

    /// One block of the encoder, on the residual stream at `h`.
    fn layer(
        &self,
        steps: &mut Steps,
        m: &Floats,
        hp: &Hparams,
        at: &Layout,
        jobs: &Jobs,
        layer: &Layer,
    ) -> Result<()> {
        let (e, d, heads, n) = (hp.n_embd, hp.head_dim(), hp.n_head, at.n);
        steps.step("norms", |b| {
            self.norm(b, m, hp, at.h, at.cur, n, layer.ln1);
            Ok(())
        })?;
        steps.step("q k v", |b| {
            for (i, w) in [&layer.q, &layer.k, &layer.v].into_iter().enumerate() {
                product(b, w, m, at.cur, at.big + i * e, n, 3 * e)?;
            }
            Ok(())
        })?;
        steps.step("rope", |b| {
            let params = [
                at.big,
                layer.qkv_bias,
                at.rope,
                at.q,
                at.k,
                at.vt,
                n,
                at.n_pad,
                e,
                d,
            ]
            .map(word);
            let grid = Grid::Plane {
                width: d / 2,
                height: at.n_pad * heads,
            };
            self.kernel(b, m, "vit_rope", &params, grid);
            Ok(())
        })?;
        for block in 0..jobs.blocks {
            let (q0, count, table) = jobs.block(block, at.block);
            self.attend(steps, m, hp, at, q0, count, table)?;
        }
        steps.step("attention out", |b| {
            product(b, &layer.out, m, at.cur, at.tmp, n, e)?;
            let (bias, gain) = (word(layer.out_bias), word(layer.ls1));
            self.add(b, m, at.h, at.tmp, n * e, e, bias, gain);
            Ok(())
        })?;
        steps.step("norms", |b| {
            self.norm(b, m, hp, at.h, at.cur, n, layer.ln2);
            Ok(())
        })?;
        steps.step("up", |b| {
            product(b, &layer.up, m, at.cur, at.big, n, hp.n_ff)?;
            let bias = word(layer.up_bias);
            self.bias(b, m, at.big, n * hp.n_ff, hp.n_ff, bias, true);
            Ok(())
        })?;
        steps.step("down", |b| {
            product(b, &layer.down, m, at.big, at.tmp, n, e)?;
            let (bias, gain) = (word(layer.down_bias), word(layer.ls2));
            self.add(b, m, at.h, at.tmp, n * e, e, bias, gain);
            Ok(())
        })
    }

    /// Attention for queries `q0..q0 + count`, every head, into `cur`:
    /// the scores, as the keys times each query; their softmax; the
    /// output, as the transposed values times each query's
    /// probabilities. `table` is the products' job table for `count`
    /// queries.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        steps: &mut Steps,
        m: &Floats,
        hp: &Hparams,
        at: &Layout,
        q0: usize,
        count: usize,
        table: (&Floats, usize, usize),
    ) -> Result<()> {
        let (e, d, heads, n_pad) = (hp.n_embd, hp.head_dim(), hp.n_head, at.n_pad);
        let chosen = |x_stride: usize, expert_bytes: usize| Chosen {
            used: heads,
            x_stride,
            expert_bytes,
            experts: heads,
            table,
            scales: (&self.c, self.ones),
        };
        let floats = size_of::<f32>();
        steps.step("scores", |b| {
            let shape = Shape {
                batch: count,
                x_step: e,
                y_step: heads * n_pad,
                tiled: true,
                row_stride: 0,
                fan: (1, 0),
                chosen: Some(chosen(d, n_pad * d * floats)),
            };
            let scale = 1.0 / (d as f32).sqrt();
            let keys: (&dyn Bound, usize) = (m, at.k * floats);
            let x = (m, at.q + q0 * e);
            b.products(
                Format::F32,
                keys,
                n_pad,
                d,
                scale,
                x,
                (m, at.scores),
                &shape,
            )
        })?;
        steps.step("softmax", |b| {
            let params = [at.scores, at.n, n_pad].map(word);
            let grid = Grid::Wide {
                groups: count * heads,
                threads: ROW_THREADS,
            };
            self.kernel(b, m, "vit_softmax", &params, grid);
            Ok(())
        })?;
        steps.step("values", |b| {
            let shape = Shape {
                batch: count,
                x_step: heads * n_pad,
                y_step: e,
                tiled: true,
                row_stride: 0,
                fan: (1, 0),
                chosen: Some(chosen(n_pad, d * n_pad * floats)),
            };
            let values: (&dyn Bound, usize) = (m, at.vt * floats);
            let y = (m, at.cur + q0 * e);
            b.products(
                Format::F32,
                values,
                d,
                n_pad,
                1.0,
                (m, at.scores),
                y,
                &shape,
            )
        })
    }
}
