//! Times the expert matvec kernels at the model's shape.
//!
//! usage: LLISP_MODEL=<model.gguf> kernel_bench [runs] [format ...]
//!
//! For each expert weight format: one batch of eight products, each a
//! different expert of 2304 rows (2304 columns for the gate and up formats,
//! 1152 for the down ones), run `runs` times (200 by default). The weights
//! are real experts from the model at LLISP_MODEL when it is set, generated
//! blocks otherwise. Formats named (as ggml names them) limit it to those. Prints the time of one batch (commit and wait
//! included, smallest and median), the time of eight products inside a
//! batch of ten times eight (its median over ten), the time eight
//! products add to a batch (what fifty times eight take beyond ten times
//! eight, over forty: the batch's own cost gone), and the weight bytes
//! read per second at each, and the median time of a batch of eight
//! one-row products, which is about what any batch costs.
//!
//! With LLISP_BENCH_JOBS set, each batch of eight is one dispatch through
//! a job table, as the engine sends a position's experts. With
//! LLISP_BENCH_CHECK set, it also checks that the job table gives exactly
//! what the eight plain products give, at several row counts.
//!
//! Then the attention formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS) at the
//! attention projections' shapes: one product to a batch, and the time a
//! product adds to a batch (a hundred to a batch against ten, each a
//! different copy of the matrix, so that none is read from the cache);
//! and the whole output head (200,058 rows of 2304) as one product to a
//! batch: in Q4_K as the file stores it, and as halves, decoded from
//! those same bytes, the way the engine keeps it now. Format names limit these too;
//! name `head` for the output head alone.

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn main() {
    bench::main();
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn main() {
    eprintln!("kernel_bench needs Metal or CUDA");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod bench {
    use std::{alloc::Layout, ptr::NonNull, sync::Arc, time::Instant};

    use llisp_runtime::{
        gguf::Gguf,
        gpu::{Chosen, Floats, Gpu, Shape, Weights},
        quant::{self, Format},
    };

    const FORMATS: [Format; 7] = [
        Format::Iq1S,
        Format::Iq2Xxs,
        Format::Iq2Xs,
        Format::Iq2S,
        Format::Q2_0,
        Format::Nvfp4,
        Format::Mxfp4,
    ];
    const PRODUCTS: usize = 8;
    const ROWS: usize = 2304;
    /// How many times over the products a long batch holds.
    const LONG: usize = 10;

    fn noise(len: usize, seed: u64) -> Vec<u8> {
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

    /// Valid blocks: finite half scales, normal MXFP4 scales.
    fn generated(format: Format, bytes: usize) -> Vec<u8> {
        let mut weights = noise(bytes, 17);
        for block in weights.chunks_exact_mut(format.block_bytes()) {
            match format {
                Format::Nvfp4 => {}
                Format::Mxfp4 => block[0] = 100 + block[0] % 56,
                Format::Q4K | Format::Q5K => {
                    block[1] = 0x20 | (block[1] & 0x8f);
                    block[3] = 0x20 | (block[3] & 0x8f);
                }
                Format::Q6K => block[209] = 0x20 | (block[209] & 0x8f),
                _ => block[1] = 0x20 | (block[1] & 0x8f),
            }
        }
        weights
    }

    /// Eight experts' weights, one after another, and where they came from.
    fn experts(model: Option<&Gguf>, format: Format, cols: usize) -> (Vec<u8>, String) {
        let bytes = format.expert_bytes(cols, ROWS);
        let tensor = model.and_then(|model| {
            model.tensors.iter().find(|t| {
                Format::from_ggml(t.kind.number) == Some(format)
                    && t.dims.len() == 3
                    && t.dims[0] as usize == cols
                    && t.dims[1] as usize == ROWS
            })
        });
        match (model, tensor) {
            (Some(model), Some(tensor)) => {
                let count = tensor.dims[2] as usize;
                let mut weights = vec![0u8; PRODUCTS * bytes];
                for (slot, chunk) in weights.chunks_exact_mut(bytes).enumerate() {
                    let expert = slot * count / PRODUCTS;
                    model
                        .read_at(tensor, (expert * bytes) as u64, chunk)
                        .expect("read the expert");
                }
                (weights, tensor.name.clone())
            }
            _ => (generated(format, PRODUCTS * bytes), "generated".to_string()),
        }
    }

    /// Sorted wall times in milliseconds of `runs` batches, each `repeat`
    /// times over eight products of `rows` rows.
    #[allow(clippy::too_many_arguments)]
    fn time(
        gpu: &Gpu,
        format: Format,
        w: &Weights,
        bytes: usize,
        (rows, cols): (usize, usize),
        x: &Floats,
        y: &Floats,
        repeat: usize,
        runs: usize,
    ) -> Vec<f64> {
        let mut times = Vec::with_capacity(runs);
        // LLISP_BENCH_JOBS: the eight products as the engine sends them
        // for one position, one dispatch through a job table.
        let table = std::env::var_os("LLISP_BENCH_JOBS").map(|_| {
            let lists = 1 + 3 * PRODUCTS;
            let mut words = vec![PRODUCTS as u32];
            for slot in 0..PRODUCTS {
                words.extend([slot as u32, 1, (lists + slot) as u32]);
            }
            words.extend((0..PRODUCTS as u32).collect::<Vec<_>>());
            let mut t = gpu.floats(words.len()).unwrap();
            for (to, from) in t.get_mut().iter_mut().zip(&words) {
                *to = f32::from_bits(*from);
            }
            let mut scales = gpu.floats(PRODUCTS).unwrap();
            scales.set(&[1.0; PRODUCTS]);
            (t, scales)
        });
        for _ in 0..runs {
            let start = Instant::now();
            let mut batch = gpu.batch().unwrap();
            for _ in 0..repeat {
                if let Some((t, scales)) = &table {
                    let shape = Shape {
                        batch: 1,
                        x_step: 0,
                        y_step: 0,
                        tiled: false,
                        row_stride: 0,
                        fan: (1, 0),
                        chosen: Some(Chosen {
                            used: PRODUCTS,
                            x_stride: 0,
                            expert_bytes: bytes,
                            experts: PRODUCTS,
                            table: (t, 0, PRODUCTS),
                            scales: (scales, 0),
                        }),
                    };
                    batch
                        .products(format, (w, 0), rows, cols, 1.0, (x, 0), (y, 0), &shape)
                        .unwrap();
                    continue;
                }
                for slot in 0..PRODUCTS {
                    batch
                        .matvec(
                            format,
                            w,
                            slot * bytes,
                            rows,
                            cols,
                            1.0,
                            (x, 0),
                            (y, slot * ROWS),
                        )
                        .unwrap();
                }
            }
            batch.run().unwrap();
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        times
    }

    /// LLISP_BENCH_CHECK: the eight products through a job table give
    /// exactly what eight plain products give, for every row count up
    /// to a few spans and for the whole matrix.
    fn same_through_jobs(
        gpu: &Gpu,
        format: Format,
        w: &Weights,
        bytes: usize,
        cols: usize,
        x: &Floats,
    ) {
        let lists = 1 + 3 * PRODUCTS;
        let mut words = vec![PRODUCTS as u32];
        for slot in 0..PRODUCTS {
            words.extend([slot as u32, 1, (lists + slot) as u32]);
        }
        words.extend(0..PRODUCTS as u32);
        let mut t = gpu.floats(words.len()).unwrap();
        for (to, from) in t.get_mut().iter_mut().zip(&words) {
            *to = f32::from_bits(*from);
        }
        let mut scales = gpu.floats(PRODUCTS).unwrap();
        scales.set(&[1.0; PRODUCTS]);
        for rows in (1..=9).chain([37, ROWS]) {
            let mut plain = gpu.floats(PRODUCTS * rows + 1).unwrap();
            let mut jobs = gpu.floats(PRODUCTS * rows + 1).unwrap();
            plain.get_mut().fill(f32::NAN);
            jobs.get_mut().fill(f32::NAN);
            let mut batch = gpu.batch().unwrap();
            for slot in 0..PRODUCTS {
                batch
                    .matvec(
                        format,
                        w,
                        slot * bytes,
                        rows,
                        cols,
                        1.0,
                        (x, 0),
                        (&plain, slot * rows),
                    )
                    .unwrap();
            }
            let shape = Shape {
                batch: 1,
                x_step: 0,
                y_step: 0,
                tiled: false,
                row_stride: 0,
                fan: (1, 0),
                chosen: Some(Chosen {
                    used: PRODUCTS,
                    x_stride: 0,
                    expert_bytes: bytes,
                    experts: PRODUCTS,
                    table: (&t, 0, PRODUCTS),
                    scales: (&scales, 0),
                }),
            };
            batch
                .products(format, (w, 0), rows, cols, 1.0, (x, 0), (&jobs, 0), &shape)
                .unwrap();
            batch.run().unwrap();
            let (a, b) = (plain.get(), jobs.get());
            assert!(
                a[..PRODUCTS * rows].iter().all(|v| v.is_finite()),
                "{}: plain left a row",
                format.name()
            );
            assert!(
                a[PRODUCTS * rows].is_nan() && b[PRODUCTS * rows].is_nan(),
                "{}: wrote past",
                format.name()
            );
            assert!(
                a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()),
                "{}: {rows} rows differ through a job table",
                format.name()
            );
        }
        // Three positions, each with all eight experts and its own input:
        // every job has three pairs.
        let positions = 3;
        let mut words = vec![PRODUCTS as u32];
        for slot in 0..PRODUCTS {
            words.extend([
                slot as u32,
                positions as u32,
                (lists + positions * slot) as u32,
            ]);
        }
        for slot in 0..PRODUCTS {
            words.extend((0..positions).map(|p| (p * PRODUCTS + slot) as u32));
        }
        let mut t = gpu.floats(words.len()).unwrap();
        for (to, from) in t.get_mut().iter_mut().zip(&words) {
            *to = f32::from_bits(*from);
        }
        let mut xs = gpu.floats(positions * cols).unwrap();
        let input: Vec<f32> = noise(positions * cols, 9)
            .iter()
            .map(|&b| (f32::from(b) - 127.5) / 128.0)
            .collect();
        xs.set(&input);
        for rows in [5, 37, ROWS] {
            let len = positions * PRODUCTS * rows;
            let mut plain = gpu.floats(len).unwrap();
            let mut jobs = gpu.floats(len).unwrap();
            plain.get_mut().fill(f32::NAN);
            jobs.get_mut().fill(f32::NAN);
            let mut batch = gpu.batch().unwrap();
            for p in 0..positions {
                for slot in 0..PRODUCTS {
                    batch
                        .matvec(
                            format,
                            w,
                            slot * bytes,
                            rows,
                            cols,
                            1.0,
                            (&xs, p * cols),
                            (&plain, (p * PRODUCTS + slot) * rows),
                        )
                        .unwrap();
                }
            }
            let shape = Shape {
                batch: positions,
                x_step: cols,
                y_step: PRODUCTS * rows,
                tiled: false,
                row_stride: 0,
                fan: (1, 0),
                chosen: Some(Chosen {
                    used: PRODUCTS,
                    x_stride: 0,
                    expert_bytes: bytes,
                    experts: PRODUCTS,
                    table: (&t, 0, PRODUCTS),
                    scales: (&scales, 0),
                }),
            };
            batch
                .products(
                    format,
                    (w, 0),
                    rows,
                    cols,
                    1.0,
                    (&xs, 0),
                    (&jobs, 0),
                    &shape,
                )
                .unwrap();
            batch.run().unwrap();
            let (a, b) = (plain.get(), jobs.get());
            assert!(
                a.iter().all(|v| v.is_finite()),
                "{}: plain left a row",
                format.name()
            );
            assert!(
                a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()),
                "{}: {rows} rows of {positions} positions differ through a job table",
                format.name()
            );
        }
        println!("{}: job table matches plain products", format.name());
    }

    pub fn main() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let runs: usize = args
            .first()
            .map(|n| n.parse().expect("runs is a number"))
            .unwrap_or(200);
        let only = args.get(1..).unwrap_or_default();
        let model =
            std::env::var_os("LLISP_MODEL").map(|path| Gguf::open(path).expect("open the model"));
        let gpu = Gpu::new().expect("a Metal device");
        println!("device: {}, {runs} runs of each batch", gpu.name());

        let empty: Vec<f64> = {
            let mut times: Vec<f64> = (0..runs)
                .map(|_| {
                    let start = Instant::now();
                    gpu.batch().unwrap().run().unwrap();
                    start.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            times
        };
        println!(
            "empty batch: min {:.3} ms, median {:.3} ms",
            empty[0],
            empty[runs / 2]
        );
        println!(
            "{:<8} {:>9} {:>10} {:>10} {:>9} {:>10} {:>9} {:>10} {:>9} {:>9}  weights",
            "format",
            "MB/batch",
            "min ms",
            "median ms",
            "GB/s",
            "10x median",
            "GB/s",
            "each ms",
            "GB/s",
            "1-row ms"
        );

        for format in FORMATS {
            if !only.is_empty() && !only.iter().any(|name| name == format.name()) {
                continue;
            }
            let cols = match format {
                Format::Q2_0 | Format::Nvfp4 | Format::Mxfp4 => 1152,
                _ => 2304,
            };
            let bytes = format.expert_bytes(cols, ROWS);
            let (weights, from) = experts(model.as_ref(), format, cols);
            let w = gpu.weights_from(&weights).unwrap();
            drop(weights);
            let mut x = gpu.floats(cols).unwrap();
            let input: Vec<f32> = noise(cols, 5)
                .iter()
                .map(|&b| (f32::from(b) - 127.5) / 128.0)
                .collect();
            x.set(&input);
            let y = gpu.floats(PRODUCTS * ROWS).unwrap();
            // Warm up: pages in, pipelines resident, the clocks up.
            time(&gpu, format, &w, bytes, (ROWS, cols), &x, &y, LONG, 30);
            let one = time(&gpu, format, &w, bytes, (ROWS, cols), &x, &y, 1, runs);
            let long = time(
                &gpu,
                format,
                &w,
                bytes,
                (ROWS, cols),
                &x,
                &y,
                LONG,
                runs.div_ceil(4),
            );
            // What a batch of eight products costs on its own: what five
            // times as many more in a batch add, the batch's fixed cost
            // gone.
            let longer = time(
                &gpu,
                format,
                &w,
                bytes,
                (ROWS, cols),
                &x,
                &y,
                5 * LONG,
                runs.div_ceil(4),
            );
            let each = (longer[longer.len() / 2] - long[long.len() / 2]) / (4 * LONG) as f64;
            let total = (PRODUCTS * bytes) as f64;
            let amortized = long[long.len() / 2] / LONG as f64;
            // Eight products of one row: what a batch costs with next to
            // no work in it.
            let tiny = time(&gpu, format, &w, bytes, (1, cols), &x, &y, 1, runs);
            if std::env::var_os("LLISP_BENCH_CHECK").is_some() {
                same_through_jobs(&gpu, format, &w, bytes, cols, &x);
            }
            println!(
                "{:<8} {:>9.2} {:>10.3} {:>10.3} {:>9.1} {:>10.4} {:>9.1} {:>10.4} {:>9.1} {:>9.3}  {from}",
                format.name(),
                total / 1e6,
                one[0],
                one[runs / 2],
                total / one[runs / 2] / 1e6,
                amortized,
                total / amortized / 1e6,
                each,
                total / each / 1e6,
                tiny[runs / 2],
            );
        }
        matrices(&gpu, model.as_ref(), runs, only);
        head(&gpu, model.as_ref(), runs, only);
    }

    const MATRIX_FORMATS: [Format; 5] = [
        Format::Q8_0,
        Format::Q4K,
        Format::Q5K,
        Format::Q6K,
        Format::Iq3Xxs,
    ];

    /// The attention projections' (rows, cols): q and gate, k and v,
    /// output, rel.
    const MATRIX_SHAPES: [(usize, usize, &str); 4] = [
        (3072, 2304, "attn_q"),
        (1024, 2304, "attn_k"),
        (2304, 3072, "attn_output"),
        (384, 2304, "attn_rel"),
    ];

    /// The output head's rows in use: the vocabulary.
    const VOCAB: usize = 200_058;
    const HEAD_COLS: usize = 2304;

    fn input(cols: usize) -> Vec<f32> {
        noise(cols, 5)
            .iter()
            .map(|&b| (f32::from(b) - 127.5) / 128.0)
            .collect()
    }

    /// Sorted wall times in milliseconds of `runs` batches of `repeat`
    /// products each, every one of the whole matrix.
    #[allow(clippy::too_many_arguments)]
    fn time_plain(
        gpu: &Gpu,
        format: Format,
        w: &Weights,
        (rows, cols): (usize, usize),
        x: &Floats,
        y: &Floats,
        repeat: usize,
        runs: usize,
    ) -> Vec<f64> {
        let mut times = Vec::with_capacity(runs);
        for _ in 0..runs {
            let start = Instant::now();
            let mut batch = gpu.batch().unwrap();
            for copy in 0..repeat {
                // A different copy of the matrix each time, as the engine
                // never reads one matrix twice in a row: one the cache
                // still holds would read faster than memory.
                let at = copy % LONG * rows * format.row_bytes(cols);
                batch
                    .matvec(format, w, at, rows, cols, 1.0, (x, 0), (y, 0))
                    .unwrap();
            }
            batch.run().unwrap();
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        times
    }

    /// The attention formats at the projections' shapes: a real tensor of
    /// that format and shape when the model has one, generated blocks
    /// otherwise.
    fn matrices(gpu: &Gpu, model: Option<&Gguf>, runs: usize, only: &[String]) {
        println!(
            "{:<8} {:>12} {:>9} {:>10} {:>10} {:>9} {:>10} {:>9}  weights",
            "format", "rows x cols", "MB", "min ms", "median ms", "GB/s", "each ms", "GB/s"
        );
        for format in MATRIX_FORMATS {
            if !only.is_empty() && !only.iter().any(|name| name == format.name()) {
                continue;
            }
            for (rows, cols, kind) in MATRIX_SHAPES {
                let bytes = rows * format.row_bytes(cols);
                let tensor = model.and_then(|model| {
                    model.tensors.iter().find(|t| {
                        Format::from_ggml(t.kind.number) == Some(format)
                            && t.dims.len() == 2
                            && t.dims[0] as usize == cols
                            && t.dims[1] as usize == rows
                            && t.name.contains(".attn_")
                    })
                });
                let (weights, from) = match (model, tensor) {
                    (Some(model), Some(tensor)) => {
                        let mut weights = vec![0u8; bytes];
                        model
                            .read_at(tensor, 0, &mut weights)
                            .expect("read the tensor");
                        (weights, tensor.name.clone())
                    }
                    _ => (generated(format, bytes), format!("generated, {kind} shape")),
                };
                let w = gpu.weights_from(&weights.repeat(LONG)).unwrap();
                drop(weights);
                let mut x = gpu.floats(cols).unwrap();
                x.set(&input(cols));
                let y = gpu.floats(rows).unwrap();
                time_plain(gpu, format, &w, (rows, cols), &x, &y, LONG, 30);
                let one = time_plain(gpu, format, &w, (rows, cols), &x, &y, 1, runs);
                let long = time_plain(
                    gpu,
                    format,
                    &w,
                    (rows, cols),
                    &x,
                    &y,
                    LONG,
                    runs.div_ceil(4),
                );
                // A product's own time: what ten times as many more
                // products in a batch add, the batch's fixed cost gone.
                let longer = time_plain(
                    gpu,
                    format,
                    &w,
                    (rows, cols),
                    &x,
                    &y,
                    10 * LONG,
                    runs.div_ceil(4),
                );
                let amortized =
                    (longer[longer.len() / 2] - long[long.len() / 2]) / (9 * LONG) as f64;
                let total = bytes as f64;
                println!(
                    "{:<8} {:>12} {:>9.2} {:>10.3} {:>10.3} {:>9.1} {:>10.4} {:>9.1}  {from}",
                    format.name(),
                    format!("{rows}x{cols}"),
                    total / 1e6,
                    one[0],
                    one[runs / 2],
                    total / one[runs / 2] / 1e6,
                    amortized,
                    total / amortized / 1e6,
                );
            }
        }
    }

    /// Page-aligned memory the device can read in place, so that a large
    /// matrix is not held twice while it is handed over.
    struct Pages {
        ptr: NonNull<u8>,
        layout: Layout,
    }

    // SAFETY: plain memory, written only before it is shared.
    unsafe impl Send for Pages {}
    unsafe impl Sync for Pages {}

    impl Pages {
        const PAGE: usize = 16384;

        fn new(len: usize) -> Pages {
            let layout =
                Layout::from_size_align(len.div_ceil(Self::PAGE) * Self::PAGE, Self::PAGE).unwrap();
            // SAFETY: a non-zero size.
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            Pages {
                ptr: NonNull::new(ptr).expect("memory for the matrix"),
                layout,
            }
        }

        fn bytes_mut(&mut self, len: usize) -> &mut [u8] {
            assert!(len <= self.layout.size());
            // SAFETY: inside the allocation, which `&mut self` holds alone.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
        }

        fn bytes(&self, len: usize) -> &[u8] {
            assert!(len <= self.layout.size());
            // SAFETY: inside the allocation.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
        }

        fn view(self: &Arc<Self>, gpu: &Gpu, len: usize) -> Weights {
            let owner: Arc<dyn Send + Sync> = Arc::clone(self) as Arc<dyn Send + Sync>;
            // SAFETY: whole pages from `alloc`, page-aligned, freed only
            // when the last owner, which the view keeps, is dropped; not
            // written while the view lives.
            unsafe { gpu.weights_in(owner, self.ptr.as_ptr(), 0, len) }.unwrap()
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: allocated in `new` with this layout.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) }
        }
    }

    /// An IEEE half from a float, rounding to nearest, ties to even: the
    /// conversion model/accel.rs keeps the projections' halves with.
    fn f32_to_f16(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let man = bits & 0x007f_ffff;
        if exp == 255 {
            return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00;
        }
        let round = |kept: u32, rest: u32, half: u32| -> u16 {
            let up = rest > half || (rest == half && kept & 1 == 1);
            (kept + u32::from(up)) as u16
        };
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = (man | 0x0080_0000) >> (1 - e);
            return sign | round(m >> 13, m & 0x1fff, 0x1000);
        }
        sign | round(((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000)
    }

    /// The whole output head, one product to a batch: in Q4_K, and the same
    /// weights decoded to halves.
    fn head(gpu: &Gpu, model: Option<&Gguf>, runs: usize, only: &[String]) {
        if !only.is_empty() && !only.iter().any(|name| name == "head" || name == "q4_K") {
            return;
        }
        let format = Format::Q4K;
        let rows = VOCAB;
        let cols = HEAD_COLS;
        let row_bytes = format.row_bytes(cols);
        let bytes = rows * row_bytes;
        let tensor = model.and_then(|model| {
            model.tensor("output.weight").filter(|t| {
                Format::from_ggml(t.kind.number) == Some(format) && t.dims[0] as usize == cols
            })
        });
        let mut q = Pages::new(bytes);
        let from = match (model, tensor) {
            (Some(model), Some(tensor)) => {
                model
                    .read_at(tensor, 0, q.bytes_mut(bytes))
                    .expect("read the head");
                tensor.name.clone()
            }
            _ => {
                q.bytes_mut(bytes)
                    .copy_from_slice(&generated(format, bytes));
                "generated".to_string()
            }
        };
        let q = Arc::new(q);
        // The same rows as halves, decoded on every core.
        let half_bytes = rows * cols * 2;
        let mut h = Pages::new(half_bytes);
        {
            let source = q.bytes(bytes);
            let threads = std::thread::available_parallelism().map_or(4, usize::from);
            let per = rows.div_ceil(threads);
            std::thread::scope(|scope| {
                for (part, out) in h
                    .bytes_mut(half_bytes)
                    .chunks_mut(per * cols * 2)
                    .enumerate()
                {
                    scope.spawn(move || {
                        let mut values = vec![0.0f32; cols];
                        for (i, out) in out.chunks_exact_mut(cols * 2).enumerate() {
                            quant::dequantize_row(
                                format,
                                source,
                                cols,
                                part * per + i,
                                &mut values,
                            );
                            for (value, half) in values.iter().zip(out.chunks_exact_mut(2)) {
                                half.copy_from_slice(&f32_to_f16(*value).to_le_bytes());
                            }
                        }
                    });
                }
            });
        }
        let h = Arc::new(h);
        let mut x = gpu.floats(cols).unwrap();
        x.set(&input(cols));
        let y = gpu.floats(rows).unwrap();
        println!("output head, {rows} rows x {cols}, one product to a batch ({from}):");
        println!(
            "{:<8} {:>9} {:>10} {:>10} {:>9} {:>9}",
            "format", "MB", "min ms", "median ms", "GB/s min", "GB/s med"
        );
        for (format, pages, len) in [(Format::Q4K, &q, bytes), (Format::F16, &h, half_bytes)] {
            let w = pages.view(gpu, len);
            time_plain(gpu, format, &w, (rows, cols), &x, &y, 1, 10);
            let times = time_plain(gpu, format, &w, (rows, cols), &x, &y, 1, runs.div_ceil(2));
            let total = len as f64;
            let median = times[times.len() / 2];
            // The product is right: the first, middle and last rows against
            // the decoder, as a fraction of each row's sum of |w x|.
            let xs = input(cols);
            let mut decoded = vec![0.0f32; cols];
            let mut worst = 0.0f64;
            for row in [0, rows / 2, rows - 1] {
                let want = quant::dot_row_f64(Format::Q4K, q.bytes(bytes), cols, row, &xs);
                quant::dequantize_row(Format::Q4K, q.bytes(bytes), cols, row, &mut decoded);
                let size: f64 = decoded
                    .iter()
                    .zip(&xs)
                    .map(|(w, x)| f64::from((w * x).abs()))
                    .sum();
                worst = worst.max((f64::from(y.get()[row]) - want).abs() / size.max(1e-30));
            }
            if format == Format::Q4K {
                assert!(worst <= 1e-5, "the Q4_K head is wrong: {worst:.2e}");
            }
            println!(
                "{:<8} {:>9.1} {:>10.3} {:>10.3} {:>9.1} {:>9.1}  rows 0, mid, last off by {worst:.1e}",
                format.name(),
                total / 1e6,
                times[0],
                median,
                total / times[0] / 1e6,
                total / median / 1e6,
            );
        }
    }
}
