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
//! batch of ten times eight (its median over ten), and the weight bytes
//! read per second at each, and the median time of a batch of eight
//! one-row products, which is about what any batch costs.

#[cfg(target_os = "macos")]
fn main() {
    bench::main();
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("kernel_bench needs Metal");
}

#[cfg(target_os = "macos")]
mod bench {
    use std::time::Instant;

    use llisp_runtime::{
        gguf::Gguf,
        gpu::{Floats, Gpu, Weights},
        quant::Format,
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
        for _ in 0..runs {
            let start = Instant::now();
            let mut batch = gpu.batch().unwrap();
            for _ in 0..repeat {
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
            "{:<8} {:>9} {:>10} {:>10} {:>9} {:>10} {:>9} {:>9}  weights",
            "format", "MB/batch", "min ms", "median ms", "GB/s", "in 10x ms", "GB/s", "1-row ms"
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
            let total = (PRODUCTS * bytes) as f64;
            let amortized = long[long.len() / 2] / LONG as f64;
            // Eight products of one row: what a batch costs with next to
            // no work in it.
            let tiny = time(&gpu, format, &w, bytes, (1, cols), &x, &y, 1, runs);
            println!(
                "{:<8} {:>9.2} {:>10.3} {:>10.3} {:>9.1} {:>10.3} {:>9.1} {:>9.3}  {from}",
                format.name(),
                total / 1e6,
                one[0],
                one[runs / 2],
                total / one[runs / 2] / 1e6,
                amortized,
                total / amortized / 1e6,
                tiny[runs / 2],
            );
        }
    }
}
