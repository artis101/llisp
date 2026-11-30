//! The device layer's kernels against the processor's decoders. Shared by
//! every device layer: each is this module's parent.

use super::*;
use crate::quant;

/// The device, or nothing where this machine has none: a test then has
/// nothing to hold to the decoders. On a Mac there always is one.
/// Whether the device has a kernel for the format. Every format has one
/// on a Mac, where two tests say so; a layer still being written skips
/// the formats it lacks.
fn kernel_for(gpu: &Gpu, format: Format) -> bool {
    if !gpu.has(format) {
        println!("skipped: no kernel for {}", format.name());
    }
    gpu.has(format)
}

fn device() -> Option<Gpu> {
    match Gpu::new() {
        Ok(gpu) => Some(gpu),
        Err(error) if cfg!(target_os = "macos") => panic!("no Metal device: {error}"),
        Err(error) => {
            println!("skipped: {error}");
            None
        }
    }
}

/// Bytes that are valid blocks of any format: arbitrary, but with
/// scales that are finite halves.
pub(crate) fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

/// Every row of `got` against the processor's decoder for `matrix`
/// (`rows` rows of `cols`) times `input`, times `scale`: within 1e-5 of
/// the row's sum of |w x|. The largest error seen, over that sum.
pub(crate) fn compare(
    format: Format,
    matrix: &[u8],
    cols: usize,
    input: &[f32],
    scale: f32,
    got: &[f32],
) -> f64 {
    let mut worst = 0.0f64;
    let mut decoded = vec![0.0f32; cols];
    for (row, &got) in got.iter().enumerate() {
        let want = f64::from(scale) * quant::dot_row_f64(format, matrix, cols, row, input);
        quant::dequantize_row(format, matrix, cols, row, &mut decoded);
        let size = f64::from(scale.abs())
            * decoded
                .iter()
                .zip(input)
                .map(|(w, x)| f64::from((w * x).abs()))
                .sum::<f64>();
        let error = (f64::from(got) - want).abs();
        assert!(
            error <= 1e-5 * size.max(1e-30),
            "{}, row {row}: got {got}, want {want}",
            format.name()
        );
        if size > 0.0 {
            worst = worst.max(error / size);
        }
    }
    worst
}

/// One format's kernel against the processor's decoder, on generated
/// blocks: every row of a matrix, at an offset into the weights. The
/// largest relative error seen.
pub(crate) fn check(format: Format, rows: usize, cols: usize, weights: &[u8]) -> f64 {
    let Some(gpu) = device() else {
        return Default::default();
    };
    if !kernel_for(&gpu, format) {
        return 0.0;
    }
    let row_bytes = format.row_bytes(cols);
    assert_eq!(weights.len(), (rows + 1) * row_bytes);
    let w = gpu.weights_from(weights).unwrap();
    let mut x = gpu.floats(cols + 3).unwrap();
    let input: Vec<f32> = (0..cols)
        .map(|c| ((c * 37 % 101) as f32 - 50.0) / 64.0)
        .collect();
    x.get_mut()[3..].copy_from_slice(&input);
    let mut y = gpu.floats(rows + 3).unwrap();
    y.get_mut().fill(f32::NAN);
    let mut batch = gpu.batch().unwrap();
    // Skip one row of weights, three inputs and two outputs.
    batch
        .matvec(format, &w, row_bytes, rows, cols, 0.5, (&x, 3), (&y, 2))
        .unwrap();
    batch.run().unwrap();
    let worst = compare(
        format,
        &weights[row_bytes..],
        cols,
        &input,
        0.5,
        &y.get()[2..2 + rows],
    );
    assert!(
        y.get()[0].is_nan() && y.get()[1].is_nan(),
        "wrote before its output"
    );
    assert!(y.get()[rows + 2].is_nan(), "wrote after its output");
    worst
}

/// Valid weights for `rows` rows of `cols` in any format with a
/// kernel, as bytes.
fn any_weights(format: Format, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    match format {
        Format::F32 => noise(rows * cols, seed)
            .iter()
            .flat_map(|&b| ((f32::from(b) - 127.5) / 96.0).to_le_bytes())
            .collect(),
        // The top halves of the plain floats above.
        Format::Bf16 => noise(rows * cols, seed)
            .iter()
            .flat_map(|&b| {
                let top = ((f32::from(b) - 127.5) / 96.0).to_bits() >> 16;
                (top as u16).to_le_bytes()
            })
            .collect(),
        Format::F16 => {
            let mut weights = noise(rows * cols * 2, seed);
            for half in weights.chunks_exact_mut(2) {
                half[1] = (half[1] & 0x80) | 0x30 | (half[1] & 0x0f);
            }
            weights
        }
        _ => {
            let mut weights = blocks(format, rows, cols, seed);
            weights.truncate(rows * format.row_bytes(cols));
            weights
        }
    }
}

/// Inputs with full 24-bit fractions, so that no sum is exact by
/// accident.
fn inputs(len: usize, seed: u64) -> Vec<f32> {
    noise(3 * len, seed)
        .chunks_exact(3)
        .map(|b| (u32::from_le_bytes([b[0], b[1], b[2], 0]) as f32 - 8388607.5) / 8388608.0)
        .collect()
}

/// The kernel for batches against the processor's decoder: a plain
/// matrix for more positions than a tile holds, with rows and columns
/// that do not fill their last tile; then experts, grouped as the
/// `bucket` kernel groups them, one with more pairs than a tile, one
/// with few and one with none.
fn tiled(format: Format, cols: usize) -> f64 {
    let Some(gpu) = device() else {
        return Default::default();
    };
    assert!(
        gpu.tiles(format),
        "{} has no kernel for batches",
        format.name()
    );
    let rows = 70;
    let row_bytes = format.row_bytes(cols);
    let experts = 3;
    let weights = any_weights(format, experts * rows, cols, 23);
    let w = gpu.weights_from(&weights).unwrap();
    let mut worst = 0.0f64;

    let batch = 37;
    let (x_step, y_step) = (cols + 5, rows + 3);
    let input = inputs(batch * x_step, 99);
    let mut x = gpu.floats(batch * x_step).unwrap();
    x.set(&input);
    let mut y = gpu.floats(batch * y_step).unwrap();
    y.get_mut().fill(f32::NAN);
    let shape = Shape {
        batch,
        x_step,
        y_step,
        tiled: true,
        row_stride: 0,
        fan: (1, 0),
        chosen: None,
    };
    let mut run = gpu.batch().unwrap();
    run.products(format, (&w, 0), rows, cols, 0.5, (&x, 0), (&y, 0), &shape)
        .unwrap();
    run.run().unwrap();
    for b in 0..batch {
        let got = &y.get()[b * y_step..][..y_step];
        let input = &input[b * x_step..][..cols];
        worst = worst.max(compare(format, &weights, cols, input, 0.5, &got[..rows]));
        assert!(
            got[rows..].iter().all(|v| v.is_nan()),
            "wrote past its output"
        );
    }

    // Twenty positions of two slots: expert 0 for 35 pairs, expert 2
    // for the other five.
    let (batch, used) = (20, 2);
    let pairs = batch * used;
    let of = |pair: usize| if pair % 8 == 3 { 2 } else { 0 };
    let (x_step, y_step) = (used * cols + 1, used * rows + 2);
    let input = inputs(batch * x_step, 7);
    let mut x = gpu.floats(batch * x_step).unwrap();
    x.set(&input);
    let mut y = gpu.floats(batch * y_step).unwrap();
    y.get_mut().fill(f32::NAN);
    let mut scales = gpu.floats(experts).unwrap();
    scales.set(&[1.0, 3.0, -2.0]);
    let jobs = 5;
    let lists = 1 + 3 * jobs;
    let (mut table, mut entries) = (vec![0u32], Vec::new());
    for expert in [0, 2] {
        let mine: Vec<u32> = (0..pairs)
            .filter(|&p| of(p) == expert)
            .map(|p| p as u32)
            .collect();
        for job in mine.chunks(TILE_PAIRS) {
            table.extend([
                expert as u32,
                job.len() as u32,
                (lists + entries.len()) as u32,
            ]);
            entries.extend_from_slice(job);
        }
    }
    table[0] = (table.len() / 3) as u32;
    table.resize(lists, 0);
    table.extend(entries);
    let mut t = gpu.floats(table.len()).unwrap();
    for (to, from) in t.get_mut().iter_mut().zip(&table) {
        *to = f32::from_bits(*from);
    }
    let shape = Shape {
        batch,
        x_step,
        y_step,
        tiled: true,
        row_stride: 0,
        fan: (1, 0),
        chosen: Some(Chosen {
            used,
            x_stride: cols,
            expert_bytes: rows * row_bytes,
            experts,
            table: (&t, 0, jobs),
            scales: (&scales, 0),
        }),
    };
    let mut run = gpu.batch().unwrap();
    run.products(format, (&w, 0), rows, cols, 0.5, (&x, 0), (&y, 0), &shape)
        .unwrap();
    run.run().unwrap();
    for pair in 0..pairs {
        let (b, slot) = (pair / used, pair % used);
        let expert = of(pair);
        let got = &y.get()[b * y_step + slot * rows..][..rows];
        let input = &input[b * x_step + slot * cols..][..cols];
        let matrix = &weights[expert * rows * row_bytes..][..rows * row_bytes];
        let scale = 0.5 * scales.get()[expert];
        worst = worst.max(compare(format, matrix, cols, input, scale, got));
    }
    for b in 0..batch {
        let after = &y.get()[b * y_step + used * rows..][..2];
        assert!(after.iter().all(|v| v.is_nan()), "wrote past its output");
    }
    worst
}

/// A matrix that lies inside a wider one, with several inputs to a
/// position, as attention uses the kernel for batches: against the
/// decoder on the same rows laid one after another.
#[test]
fn a_matrix_inside_a_wider_one_matches_the_decoder() {
    let Some(gpu) = device() else {
        return Default::default();
    };
    let format = Format::F16;
    let (rows, cols, stride, skip) = (50, 128, 1024, 256);
    let (batch, used) = (13, 3);
    let plain = any_weights(format, rows, cols, 31);
    // Each row at `skip` halves into a row of `stride`, among others.
    let mut wide = any_weights(format, rows, stride, 5);
    for (to, from) in wide
        .chunks_exact_mut(stride * 2)
        .zip(plain.chunks_exact(cols * 2))
    {
        to[skip * 2..(skip + cols) * 2].copy_from_slice(from);
    }
    let w = gpu.weights_from(&wide).unwrap();
    let (x_step, y_step) = (used * cols + 7, used * rows + 5);
    let input = inputs(batch * x_step, 3);
    let mut x = gpu.floats(batch * x_step).unwrap();
    x.set(&input);
    let mut y = gpu.floats(batch * y_step).unwrap();
    y.get_mut().fill(f32::NAN);
    let shape = Shape {
        batch,
        x_step,
        y_step,
        tiled: true,
        row_stride: stride * 2,
        fan: (used, cols),
        chosen: None,
    };
    let mut run = gpu.batch().unwrap();
    run.products(
        format,
        (&w, skip * 2),
        rows,
        cols,
        0.5,
        (&x, 0),
        (&y, 0),
        &shape,
    )
    .unwrap();
    run.run().unwrap();
    for b in 0..batch {
        for slot in 0..used {
            let got = &y.get()[b * y_step + slot * rows..][..rows];
            let input = &input[b * x_step + slot * cols..][..cols];
            compare(format, &plain, cols, input, 0.5, got);
        }
        let after = &y.get()[b * y_step + used * rows..][..5];
        assert!(after.iter().all(|v| v.is_nan()), "wrote past its output");
    }
}

/// In half precision a tiled product keeps about three digits: against
/// the same product in single precision, for every format.
#[cfg(target_os = "macos")]
#[test]
fn half_precision_tiles_stay_close() {
    let gpu = Gpu::open(true).expect("this Mac has a Metal device");
    let (rows, batch) = (70, 37);
    for kernel in MATVEC.iter().filter(|kernel| kernel.tiled) {
        let format = kernel.format;
        let cols = match format {
            Format::F32 | Format::F16 | Format::Q8_0 => 2304,
            _ => model_cols(format),
        };
        let mut weights = any_weights(format, rows, cols, 23);
        if format == Format::Mxfp4 {
            // Scales a half can hold: 2^-8 to 2^3.
            for block in weights.chunks_exact_mut(format.block_bytes()) {
                block[0] = 120 + block[0] % 12;
            }
        }
        let w = gpu.weights_from(&weights).unwrap();
        let mut x = gpu.floats(batch * cols).unwrap();
        x.set(&inputs(batch * cols, 99));
        let shape = Shape {
            batch,
            x_step: cols,
            y_step: rows,
            tiled: true,
            row_stride: 0,
            fan: (1, 0),
            chosen: None,
        };
        let outputs: Vec<Vec<f32>> = [false, true]
            .into_iter()
            .map(|half| {
                let y = gpu.floats(batch * rows).unwrap();
                let mut run = gpu.batch().unwrap();
                run.half(half);
                run.products(format, (&w, 0), rows, cols, 1.0, (&x, 0), (&y, 0), &shape)
                    .unwrap();
                run.run().unwrap();
                y.get().to_vec()
            })
            .collect();
        let (single, half) = (&outputs[0], &outputs[1]);
        let rms =
            (single.iter().map(|&v| f64::from(v * v)).sum::<f64>() / single.len() as f64).sqrt();
        let apart = single
            .iter()
            .zip(half)
            .map(|(a, b)| f64::from((a - b).abs()))
            .fold(0.0, f64::max)
            / rms;
        println!("{}: in half precision, apart by {apart:.2e}", format.name());
        assert!(apart > 0.0 && apart < 1e-2, "{}: {apart}", format.name());
    }
}

/// Every format with a kernel for batches, at the model's widths and,
/// for plain floats, at a width that is not whole tiles.
#[test]
fn the_kernel_for_batches_matches_the_decoder() {
    for kernel in MATVEC.iter().filter(|kernel| kernel.tiled) {
        let format = kernel.format;
        let cols = match format {
            Format::F32 => 1200,
            Format::F16 | Format::Q8_0 => 2304,
            _ => model_cols(format),
        };
        let worst = tiled(format, cols);
        println!(
            "{}: in tiles, largest relative error {worst:.2e}",
            format.name()
        );
    }
}

#[test]
fn q8_0_matches_the_decoder() {
    let (rows, cols) = (37, 2304);
    let mut weights = noise((rows + 1) * Format::Q8_0.row_bytes(cols), 7);
    // Keep each block's scale a small finite half: 0x2xxx.
    for block in weights.chunks_exact_mut(34) {
        block[1] = 0x20 | (block[1] & 0x0f);
    }
    check(Format::Q8_0, rows, cols, &weights);
}

#[test]
fn f16_matches_the_decoder() {
    let (rows, cols) = (19, 2304);
    let mut weights = noise((rows + 1) * Format::F16.row_bytes(cols), 11);
    // Finite halves of moderate size.
    for half in weights.chunks_exact_mut(2) {
        half[1] = (half[1] & 0x80) | 0x30 | (half[1] & 0x0f);
    }
    check(Format::F16, rows, cols, &weights);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn the_feed_forward_steps_match_plain_arithmetic() {
    let Some(gpu) = device() else {
        return Default::default();
    };
    let (experts, n_ff) = (3, 40);
    let mut input = gpu.floats(experts * 2 * n_ff).unwrap();
    let values: Vec<f32> = (0..experts * 2 * n_ff)
        .map(|i| (i as f32 - 100.0) / 9.0)
        .collect();
    input.set(&values);
    let hidden = gpu.floats(experts * n_ff).unwrap();
    let mut weights = gpu.floats(experts).unwrap();
    weights.set(&[0.5, 2.0, -1.0]);
    let out = gpu.floats(n_ff).unwrap();
    let mut batch = gpu.batch().unwrap();
    batch
        .situ(&input, &hidden, experts, n_ff, 4.0, 25.0)
        .unwrap();
    batch
        .weighted_sum(&hidden, &weights, &out, experts, n_ff)
        .unwrap();
    batch.run().unwrap();
    for i in 0..n_ff {
        let mut want = 0.0f32;
        for e in 0..experts {
            let gate = values[e * 2 * n_ff + i];
            let up = values[e * 2 * n_ff + n_ff + i];
            let act = (gate * 0.25).tanh() * 4.0 * (1.0 / (1.0 + (-gate).exp()));
            want += act * ((up * (1.0 / 25.0)).tanh() * 25.0) * [0.5, 2.0, -1.0][e];
        }
        let got = out.get()[i];
        assert!(
            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
            "{i}: got {got}, want {want}"
        );
    }
}

/// Generated blocks of `format`, `rows + 1` rows of `cols`, made valid:
/// every half scale a finite half of either sign, and every MXFP4
/// scale a normal power of two. NVFP4 scales may be any byte; the
/// first block of the second row, where `check` starts, gets the ones
/// ggml decodes oddly.
pub(crate) fn blocks(format: Format, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut weights = noise((rows + 1) * format.row_bytes(cols), seed);
    for block in weights.chunks_exact_mut(format.block_bytes()) {
        match format {
            Format::Nvfp4 => {}
            // 2^-28 to 2^27.
            Format::Mxfp4 => block[0] = 100 + block[0] % 56,
            // `d` and `dmin`.
            Format::Q4K | Format::Q5K => {
                block[1] = 0x20 | (block[1] & 0x8f);
                block[3] = 0x20 | (block[3] & 0x8f);
            }
            // `d` is last.
            Format::Q6K => block[209] = 0x20 | (block[209] & 0x8f),
            _ => block[1] = 0x20 | (block[1] & 0x8f),
        }
    }
    if format == Format::Nvfp4 {
        // The first block the kernel reads: `check` skips one row.
        let at = format.row_bytes(cols);
        weights[at..at + 4].copy_from_slice(&[0x00, 0x7f, 0xff, 0xb8]);
    }
    weights
}

/// The model's shape for each format: 2304 columns for the gate and up
/// experts, 1152 for the down experts.
pub(crate) fn model_cols(format: Format) -> usize {
    match format {
        Format::Q2_0 | Format::Nvfp4 | Format::Mxfp4 => 1152,
        _ => 2304,
    }
}

/// The formats of the expert tensors.
pub(crate) const EXPERT_FORMATS: [Format; 7] = [
    Format::Q2_0,
    Format::Nvfp4,
    Format::Mxfp4,
    Format::Iq1S,
    Format::Iq2Xxs,
    Format::Iq2Xs,
    Format::Iq2S,
];

fn generated(format: Format) {
    let cols = model_cols(format);
    let mut worst = 0.0f64;
    // A whole expert, and a few odd rows.
    for (rows, seed) in [(2304, 11), (37, 5)] {
        worst = worst.max(check(format, rows, cols, &blocks(format, rows, cols, seed)));
    }
    println!(
        "{}: generated blocks, largest relative error {worst:.2e}",
        format.name()
    );
}

#[test]
fn q2_0_matches_the_decoder() {
    generated(Format::Q2_0);
}

#[test]
fn nvfp4_matches_the_decoder() {
    generated(Format::Nvfp4);
}

#[test]
fn mxfp4_matches_the_decoder() {
    generated(Format::Mxfp4);
}

#[test]
fn iq1_s_matches_the_decoder() {
    generated(Format::Iq1S);
}

#[test]
fn iq2_xxs_matches_the_decoder() {
    generated(Format::Iq2Xxs);
}

#[test]
fn iq2_xs_matches_the_decoder() {
    generated(Format::Iq2Xs);
}

#[test]
fn iq2_s_matches_the_decoder() {
    generated(Format::Iq2S);
}

/// The formats of the attention projections and the output head.
pub(crate) const MATRIX_FORMATS: [Format; 4] =
    [Format::Q4K, Format::Q5K, Format::Q6K, Format::Iq3Xxs];

/// The attention projections' and the output head's tensor names, as
/// the name ends.
const MATRIX_NAMES: [&str; 7] = [
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".attn_gate.weight",
    ".attn_rel.weight",
    "output.weight",
];

/// Generated blocks at the attention projections' shapes (rows, cols):
/// q and gate, k and v, output, rel, and a few odd rows.
fn generated_matrices(format: Format) {
    let mut worst = 0.0f64;
    for (rows, cols, seed) in [
        (3072, 2304, 3),
        (1024, 2304, 5),
        (2304, 3072, 7),
        (384, 2304, 9),
        (37, 3072, 13),
    ] {
        worst = worst.max(check(format, rows, cols, &blocks(format, rows, cols, seed)));
    }
    println!(
        "{}: generated blocks, largest relative error {worst:.2e}",
        format.name()
    );
}

#[test]
fn q4_k_matches_the_decoder() {
    generated_matrices(Format::Q4K);
}

#[test]
fn q5_k_matches_the_decoder() {
    generated_matrices(Format::Q5K);
}

#[test]
fn q6_k_matches_the_decoder() {
    generated_matrices(Format::Q6K);
}

#[test]
fn iq3_xxs_matches_the_decoder() {
    generated_matrices(Format::Iq3Xxs);
}

#[test]
fn every_matrix_format_has_a_kernel() {
    let Some(gpu) = device() else {
        return Default::default();
    };
    for format in MATRIX_FORMATS {
        assert!(gpu.has(format), "{}", format.name());
    }
}

/// Rows `start..start + count` of a real tensor `[cols, rows]` times a
/// fixed input, on the device, against the decoder. The largest
/// relative error seen.
fn real_rows(
    gpu: &Gpu,
    file: &crate::gguf::Gguf,
    tensor: &crate::gguf::TensorInfo,
    format: Format,
    start: usize,
    count: usize,
) -> f64 {
    let cols = tensor.dims[0] as usize;
    let row_bytes = format.row_bytes(cols);
    let mut weights = vec![0u8; count * row_bytes];
    file.read_at(tensor, (start * row_bytes) as u64, &mut weights)
        .unwrap();
    let w = gpu.weights_from(&weights).unwrap();
    // Full 24-bit fractions, so that no sum is exact by accident.
    let input: Vec<f32> = noise(3 * cols, 77)
        .chunks_exact(3)
        .map(|b| (u32::from_le_bytes([b[0], b[1], b[2], 0]) as f32 - 8388607.5) / 8388608.0)
        .collect();
    let mut x = gpu.floats(cols).unwrap();
    x.set(&input);
    let y = gpu.floats(count).unwrap();
    let mut batch = gpu.batch().unwrap();
    batch
        .matvec(format, &w, 0, count, cols, 1.0, (&x, 0), (&y, 0))
        .unwrap();
    batch.run().unwrap();
    compare(format, &weights, cols, &input, 1.0, y.get())
}

/// Each attention format on real weights from the model at
/// LLISP_MODEL: a few hundred rows of the first and last tensor in
/// that format among the attention projections and the output head,
/// and for the output head also the last of the rows the vocabulary
/// uses.
#[test]
fn real_matrix_weights_match_the_decoder() {
    let Some(path) = std::env::var_os("LLISP_MODEL") else {
        println!("skipped: set LLISP_MODEL to a model file to run");
        return;
    };
    let file = crate::gguf::Gguf::open(&path).unwrap();
    let Some(gpu) = device() else {
        return Default::default();
    };
    // The output head's rows past the vocabulary are padding.
    const VOCAB: usize = 200_058;
    for format in MATRIX_FORMATS {
        if !kernel_for(&gpu, format) {
            continue;
        }
        let tensors: Vec<_> = file
            .tensors
            .iter()
            .filter(|t| {
                Format::from_ggml(t.kind.number) == Some(format)
                    && t.dims.len() == 2
                    && MATRIX_NAMES.iter().any(|name| t.name.ends_with(name))
            })
            .collect();
        assert!(
            !tensors.is_empty(),
            "no attention tensor is {}",
            format.name()
        );
        // The first and the last, and one of 3072 columns if any is.
        let mut chosen = vec![tensors[0], tensors[tensors.len() - 1]];
        chosen.extend(tensors.iter().find(|t| t.dims[0] == 3072));
        chosen.sort_by_key(|t| t.name.clone());
        chosen.dedup_by_key(|t| t.name.clone());
        if let Some(head) = tensors.iter().find(|t| t.name == "output.weight") {
            chosen.retain(|t| t.name != "output.weight");
            chosen.push(head);
        }
        for tensor in chosen {
            let rows = tensor.dims[1] as usize;
            let mut parts = vec![(0, rows.min(300))];
            if tensor.name == "output.weight" {
                let end = rows.min(VOCAB);
                parts.push((end / 2, 256));
                parts.push((end - 300, 300));
            } else if rows > 300 {
                parts.push((rows - 100, 100));
            }
            let mut worst = 0.0f64;
            for &(start, count) in &parts {
                worst = worst.max(real_rows(&gpu, &file, tensor, format, start, count));
            }
            println!(
                "{}: {} {:?}, rows {parts:?}, largest relative error {worst:.2e}",
                format.name(),
                tensor.name,
                tensor.dims
            );
        }
    }
}

/// Experts through a job table, as the engine sends a batch's experts,
/// against one plain product for each (position, slot): the same bits.
/// Three positions of two slots each over three experts, so that a job
/// has entries from more than one position, and row counts that leave
/// the last span of rows short.
#[cfg(target_os = "macos")]
#[test]
fn experts_through_a_job_table_are_plain_products() {
    let Some(gpu) = device() else {
        return;
    };
    const EXPERTS: usize = 3;
    const POSITIONS: usize = 3;
    const USED: usize = 2;
    // Each position's two experts, and each expert's factor.
    let chose: [[usize; USED]; POSITIONS] = [[0, 2], [1, 0], [2, 1]];
    let factors = [1.0f32, 0.5, 2.0];
    for format in EXPERT_FORMATS {
        if !kernel_for(&gpu, format) {
            continue;
        }
        let cols = model_cols(format);
        for rows in [1, 2, 3, 4, 5, 7, 9, 37] {
            let expert_bytes = rows * format.row_bytes(cols);
            let mut bytes = blocks(format, EXPERTS * rows, cols, rows as u64);
            bytes.truncate(EXPERTS * expert_bytes);
            let w = gpu.weights_from(&bytes).unwrap();
            // The job table: one job per expert, its (position, slot)
            // entries in position order.
            let lists = 1 + 3 * EXPERTS;
            let mut words = vec![EXPERTS as u32];
            let mut entries = Vec::new();
            for expert in 0..EXPERTS {
                let mine: Vec<u32> = (0..POSITIONS * USED)
                    .filter(|&e| chose[e / USED][e % USED] == expert)
                    .map(|e| e as u32)
                    .collect();
                words.extend([
                    expert as u32,
                    mine.len() as u32,
                    (lists + entries.len()) as u32,
                ]);
                entries.extend(mine);
            }
            words.extend(entries);
            let mut table = gpu.floats(words.len()).unwrap();
            for (to, from) in table.get_mut().iter_mut().zip(&words) {
                *to = f32::from_bits(*from);
            }
            let mut scales = gpu.floats(EXPERTS).unwrap();
            scales.set(&factors);
            let mut x = gpu.floats(POSITIONS * USED * cols).unwrap();
            x.set(&inputs(POSITIONS * USED * cols, 3));
            let mut jobs = gpu.floats(POSITIONS * USED * rows + 1).unwrap();
            let mut plain = gpu.floats(POSITIONS * USED * rows + 1).unwrap();
            jobs.get_mut().fill(f32::NAN);
            plain.get_mut().fill(f32::NAN);
            let shape = Shape {
                batch: POSITIONS,
                x_step: USED * cols,
                y_step: USED * rows,
                tiled: false,
                row_stride: 0,
                fan: (1, 0),
                chosen: Some(Chosen {
                    used: USED,
                    x_stride: cols,
                    expert_bytes,
                    experts: EXPERTS,
                    table: (&table, 0, EXPERTS),
                    scales: (&scales, 0),
                }),
            };
            let mut batch = gpu.batch().unwrap();
            batch
                .products(
                    format,
                    (&w, 0),
                    rows,
                    cols,
                    1.0,
                    (&x, 0),
                    (&jobs, 0),
                    &shape,
                )
                .unwrap();
            for entry in 0..POSITIONS * USED {
                let expert = chose[entry / USED][entry % USED];
                batch
                    .matvec(
                        format,
                        &w,
                        expert * expert_bytes,
                        rows,
                        cols,
                        factors[expert],
                        (&x, entry * cols),
                        (&plain, entry * rows),
                    )
                    .unwrap();
            }
            batch.run().unwrap();
            let (a, b) = (jobs.get(), plain.get());
            assert!(
                a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()),
                "{}: {rows} rows differ through a job table",
                format.name()
            );
        }
    }
}

#[test]
fn every_expert_format_has_a_kernel() {
    let Some(gpu) = device() else {
        return Default::default();
    };
    for format in EXPERT_FORMATS {
        assert!(gpu.has(format), "{}", format.name());
    }
}

#[test]
fn misaligned_weights_are_refused() {
    let Some(gpu) = device() else {
        return Default::default();
    };
    let w = gpu.weights_from(&blocks(Format::Nvfp4, 1, 64, 3)).unwrap();
    let x = gpu.floats(64).unwrap();
    let y = gpu.floats(1).unwrap();
    let mut batch = gpu.batch().unwrap();
    assert!(
        batch
            .matvec(Format::Nvfp4, &w, 2, 1, 64, 1.0, (&x, 0), (&y, 0))
            .is_err()
    );
    batch.run().unwrap();
}

/// The entries of a generated `constant uint2 name[] = { ... };`, each
/// pair of words put back together, low word first.
#[cfg(target_os = "macos")]
fn metal_table(source: &str) -> Vec<u64> {
    let body = &source[source.find("= {").unwrap() + 3..source.rfind("};").unwrap()];
    let words: Vec<u64> = body
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|v| !v.is_empty())
        .map(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).unwrap())
        .collect();
    words
        .chunks_exact(2)
        .map(|pair| pair[0] | pair[1] << 32)
        .collect()
}

/// The generated tables hold what quant::tables does.
#[cfg(target_os = "macos")]
#[test]
fn the_kernel_tables_are_ggml_s() {
    use quant::tables;
    for (source, want) in [
        (
            include_str!("../kernels/gpu/iq2_xxs_grid.metal"),
            &tables::IQ2XXS_GRID[..],
        ),
        (
            include_str!("../kernels/gpu/iq2_xs_grid.metal"),
            &tables::IQ2XS_GRID[..],
        ),
        (
            include_str!("../kernels/gpu/iq2_s_grid.metal"),
            &tables::IQ2S_GRID[..],
        ),
        (
            include_str!("../kernels/gpu/iq1_s_grid.metal"),
            &tables::IQ1S_GRID[..],
        ),
    ] {
        assert_eq!(metal_table(source), want);
    }
    // A table of single words: `constant uint name[] = { ... };`.
    let source = include_str!("../kernels/gpu/iq3_xxs_grid.metal");
    let body = &source[source.find("= {").unwrap() + 3..source.rfind("};").unwrap()];
    let words: Vec<u32> = body
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|v| !v.is_empty())
        .map(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap())
        .collect();
    assert_eq!(words, tables::IQ3XXS_GRID);
}

/// The value of the IEEE half `bits`, for a normal number or zero.
#[cfg(target_os = "macos")]
fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 31);
    let mantissa = f32::from(bits & 0x3ff);
    if exponent == 0 {
        assert_eq!(mantissa, 0.0, "a subnormal half");
        return 0.0;
    }
    assert!(exponent < 31, "an infinite or NaN half");
    sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
}

/// The grids the IQ1_S and IQ2 matvecs read as halves hold exactly the
/// values of quant::tables.
#[cfg(target_os = "macos")]
#[test]
fn the_half_grids_hold_the_tables_values() {
    use quant::tables;
    for (format, grid, signed) in [
        (Format::Iq2Xxs, &tables::IQ2XXS_GRID[..], false),
        (Format::Iq2Xs, &tables::IQ2XS_GRID[..], false),
        (Format::Iq2S, &tables::IQ2S_GRID[..], false),
        (Format::Iq1S, &tables::IQ1S_GRID[..], true),
    ] {
        let (_, entries) = half_grid(format).unwrap();
        assert_eq!(entries.len(), grid.len());
        for (words, &entry) in entries.iter().zip(grid) {
            for j in 0..8 {
                let half = (words[j / 2] >> (16 * (j % 2))) as u16;
                let byte = (entry >> (8 * j)) as u8;
                let want = if signed {
                    f32::from(byte as i8)
                } else {
                    f32::from(byte)
                };
                assert_eq!(half_value(half), want, "{}", format.name());
            }
        }
    }
}

/// The numbers of a generated table, `... name[n] = { ... };`, in order.
fn table_words(source: &str) -> Vec<u64> {
    let body = &source[source.find("= {").unwrap() + 3..source.rfind("};").unwrap()];
    body.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|v| !v.is_empty())
        .map(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).unwrap())
        .collect()
}

/// The generated CUDA tables hold what quant::tables does: a 64-bit
/// entry as two words, low word first, and IQ3_XXS's as single words.
#[test]
fn the_cuda_kernel_tables_are_ggml_s() {
    use quant::tables;
    for (source, want) in [
        (
            include_str!("../kernels/cuda/iq2_xxs_grid.cuh"),
            &tables::IQ2XXS_GRID[..],
        ),
        (
            include_str!("../kernels/cuda/iq2_xs_grid.cuh"),
            &tables::IQ2XS_GRID[..],
        ),
        (
            include_str!("../kernels/cuda/iq2_s_grid.cuh"),
            &tables::IQ2S_GRID[..],
        ),
        (
            include_str!("../kernels/cuda/iq1_s_grid.cuh"),
            &tables::IQ1S_GRID[..],
        ),
    ] {
        let entries: Vec<u64> = table_words(source)
            .chunks_exact(2)
            .map(|pair| pair[0] | pair[1] << 32)
            .collect();
        assert_eq!(entries, want);
    }
    let words = table_words(include_str!("../kernels/cuda/iq3_xxs_grid.cuh"));
    let want: Vec<u64> = tables::IQ3XXS_GRID.iter().map(|&v| u64::from(v)).collect();
    assert_eq!(words, want);
    let ue4m3 = table_words(include_str!("../kernels/cuda/tables.cuh"));
    let want_ue4m3: Vec<u64> = (0..=255u8)
        .map(|b| u64::from(quant::ue4m3_to_f32_half(b).to_bits()))
        .collect();
    assert_eq!(ue4m3, want_ue4m3);
}

/// Each expert format on real weights from the model at LLISP_MODEL:
/// two experts of the first tensor in that format.
#[test]
fn real_expert_weights_match_the_decoder() {
    let Some(path) = std::env::var_os("LLISP_MODEL") else {
        println!("skipped: set LLISP_MODEL to a model file to run");
        return;
    };
    let file = crate::gguf::Gguf::open(&path).unwrap();
    let Some(gpu) = device() else {
        return Default::default();
    };
    for format in EXPERT_FORMATS {
        if !kernel_for(&gpu, format) {
            continue;
        }
        let tensor = file
            .tensors
            .iter()
            .find(|t| {
                Format::from_ggml(t.kind.number) == Some(format)
                    && t.dims.len() == 3
                    && (t.name.ends_with("ffn_gate_up_exps.weight")
                        || t.name.ends_with("ffn_down_exps.weight"))
            })
            .unwrap_or_else(|| panic!("no expert tensor is {}", format.name()));
        let (cols, rows, experts) = (
            tensor.dims[0] as usize,
            tensor.dims[1] as usize,
            tensor.dims[2] as usize,
        );
        let bytes = format.expert_bytes(cols, rows);
        let chosen = [0, experts - 1];
        let mut weights = vec![0u8; chosen.len() * bytes];
        for (slot, &expert) in chosen.iter().enumerate() {
            file.read_at(
                tensor,
                (expert * bytes) as u64,
                &mut weights[slot * bytes..][..bytes],
            )
            .unwrap();
        }
        let w = gpu.weights_from(&weights).unwrap();
        // Full 24-bit fractions, so that no sum is exact by accident.
        let input: Vec<f32> = noise(3 * cols, 99)
            .chunks_exact(3)
            .map(|b| (u32::from_le_bytes([b[0], b[1], b[2], 0]) as f32 - 8388607.5) / 8388608.0)
            .collect();
        let mut x = gpu.floats(cols).unwrap();
        x.set(&input);
        let y = gpu.floats(chosen.len() * rows).unwrap();
        let mut batch = gpu.batch().unwrap();
        for slot in 0..chosen.len() {
            batch
                .matvec(
                    format,
                    &w,
                    slot * bytes,
                    rows,
                    cols,
                    1.0,
                    (&x, 0),
                    (&y, slot * rows),
                )
                .unwrap();
        }
        batch.run().unwrap();
        let mut worst = 0.0f64;
        for slot in 0..chosen.len() {
            let matrix = &weights[slot * bytes..][..bytes];
            worst = worst.max(compare(
                format,
                matrix,
                cols,
                &input,
                1.0,
                &y.get()[slot * rows..][..rows],
            ));
        }
        println!(
            "{}: {} experts {chosen:?}, largest relative error {worst:.2e}",
            format.name(),
            tensor.name
        );
    }
}
