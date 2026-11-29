//! What one kernel run costs on this device when it has almost nothing to
//! do: the floor under a position that is thousands of small runs.

use std::time::Instant;

use llisp_runtime::gpu::{Gpu, Grid};

fn main() {
    let gpu = Gpu::new().expect("a Metal device");
    let m = gpu.floats(1 << 20).expect("memory");
    let c = gpu.floats(1 << 16).expect("memory");
    let none = u32::MAX;
    let time =
        |label: &str, runs: usize, encode: &dyn Fn(&mut llisp_runtime::gpu::Batch, usize)| {
            let mut best = f64::MAX;
            for _ in 0..20 {
                let mut batch = gpu.batch().expect("a batch");
                for i in 0..runs {
                    encode(&mut batch, i);
                }
                let started = Instant::now();
                batch.run().expect("the batch runs");
                best = best.min(started.elapsed().as_secs_f64());
            }
            println!("{label:<44} {:>8.1} us per run", best * 1e6 / runs as f64);
        };
    let norm = |rows: u32, n: u32| [0, 400_000, rows, n, 0, 1e-6f32.to_bits(), none, none];
    time("norm_rows, 1 row of 2304", 2000, &|b, _| {
        b.graph(
            "norm_rows",
            &m,
            &c,
            [None, None],
            &norm(1, 2304),
            Grid::Groups(1),
        );
    });
    time("norm_wide, 1 row of 2304", 2000, &|b, _| {
        let wide = Grid::Wide {
            groups: 1,
            threads: 256,
        };
        b.graph("norm_wide", &m, &c, [None, None], &norm(1, 2304), wide);
    });
    time("norm_rows, 24 rows of 128", 2000, &|b, _| {
        b.graph(
            "norm_rows",
            &m,
            &c,
            [None, None],
            &norm(24, 128),
            Grid::Groups(24),
        );
    });
    time("situ_at, 9216 threads", 2000, &|b, _| {
        let p = [8, 1152, 0, 400_000, 4.0f32.to_bits(), 25.0f32.to_bits()];
        b.graph("situ_at", &m, &c, [None, None], &p, Grid::Threads(9216));
    });
    time("alternating norm_rows and situ_at", 2000, &|b, i| {
        if i % 2 == 0 {
            b.graph(
                "norm_rows",
                &m,
                &c,
                [None, None],
                &norm(1, 2304),
                Grid::Groups(1),
            );
        } else {
            let p = [8, 1152, 0, 400_000, 4.0f32.to_bits(), 25.0f32.to_bits()];
            b.graph("situ_at", &m, &c, [None, None], &p, Grid::Threads(9216));
        }
    });
    time("weighted_sum_at, 2304 threads", 2000, &|b, _| {
        let p = [8, 2304, 0, 300_000, 400_000];
        b.graph(
            "weighted_sum_at",
            &m,
            &c,
            [None, None],
            &p,
            Grid::Threads(2304),
        );
    });
    time("topk, 128 threads", 2000, &|b, _| {
        let p = [128, 8, 0, none, 300_000, 300_100, 8.0f32.to_bits()];
        b.graph(
            "topk",
            &m,
            &c,
            [None, None],
            &p,
            Grid::Wide {
                groups: 1,
                threads: 128,
            },
        );
    });
}
