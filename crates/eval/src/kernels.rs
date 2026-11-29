//! Kernel correctness: does each kernel match a CPU reference within
//! tolerance, for every shape used?
//!
//! The reference in [`crate::reference`] is ported from ggml's source and
//! shares no code with any kernel, so agreement means something. A kernel
//! sums in f32 in its own order while the reference sums in f64, so the two
//! are compared against a bound that scales with the size of the terms, not
//! for equality.

use std::time::Instant;

use llisp_runtime::{
    DeviceLayer, WeightFormat,
    device::{floats, floats_mut},
};
use serde_json::{Value, json};

use crate::{Report, Stamp, Suite, reference};

/// Allowed error, as a fraction of the sum of the absolute terms of a row.
///
/// Measured error on these shapes is about 5e-8 of that sum. The bound sits
/// two orders above it, to leave room for a kernel that sums in another
/// order, and far below what a misread nibble or scale produces, which is of
/// the order of the sum itself.
const TOLERANCE: f64 = 1e-5;

/// Shapes every matvec kernel is checked on, as (rows, columns). Columns
/// are multiples of 64, the largest block. The larger shapes are Inkling 2
/// Mini's: an embedding width of 2304 and a feed-forward width of 1152.
const SHAPES: [(usize, usize); 7] = [
    (1, 64),
    (3, 128),
    (17, 192),
    (1, 2304),
    (1152, 2304),
    (2304, 1152),
    (2304, 2304),
];

/// A small deterministic generator, so every run checks the same data.
struct Lcg(u64);

impl Lcg {
    /// The next value in -1.0..1.0.
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// Run the suite on one device: every weight format on every shape.
pub fn run(device: &mut dyn DeviceLayer, build: &str) -> Report {
    let mut cases = Vec::new();
    for format in WeightFormat::ALL {
        for (rows, cols) in SHAPES {
            cases.push(matvec_case(device, format, rows, cols));
        }
    }
    let passed = cases.iter().all(|case| case["passed"] == true);
    Report {
        suite: Suite::KernelCorrectness,
        stamp: Stamp {
            device: device.name(),
            build: build.to_string(),
            model_hash: "none".to_string(),
        },
        passed,
        results: json!({ "tolerance": TOLERANCE, "cases": cases }),
    }
}

fn matvec_case(
    device: &mut dyn DeviceLayer,
    format: WeightFormat,
    rows: usize,
    cols: usize,
) -> Value {
    let case = |passed: bool, detail: Value| {
        let mut case = json!({
            "kernel": format!("matvec_{}", format.name()),
            "rows": rows,
            "cols": cols,
            "passed": passed,
        });
        case.as_object_mut()
            .expect("an object")
            .extend(detail.as_object().cloned().unwrap_or_default());
        case
    };

    // Weights of mixed magnitude, so block scales differ; quantized by the
    // reference quantizer, as a model file would be.
    let mut random = Lcg(0x5eed ^ ((rows as u64) << 32) ^ cols as u64);
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| {
            random.next()
                * if (i / 64).is_multiple_of(3) {
                    0.02
                } else {
                    1.5
                }
        })
        .collect();
    let weights = reference::quantize(format, &values);
    let input: Vec<f32> = (0..cols).map(|_| random.next()).collect();

    let reference_started = Instant::now();
    let (expected, magnitude) = reference::matvec(format, &weights, rows, cols, &input);
    let reference_ms = reference_started.elapsed().as_secs_f64() * 1e3;

    let run = |device: &mut dyn DeviceLayer| -> llisp_engine::Result<(Vec<f32>, f64)> {
        let w = device.alloc(weights.len())?;
        let x = device.alloc(std::mem::size_of_val(input.as_slice()))?;
        let y = device.alloc(rows * size_of::<f32>())?;
        device.bytes_mut(w)[..weights.len()].copy_from_slice(&weights);
        floats_mut(device.bytes_mut(x))[..cols].copy_from_slice(&input);
        // Once to warm up, then timed.
        let warm = device.matvec(format, w, rows, cols, x, y);
        floats_mut(device.bytes_mut(y)).fill(f32::NAN);
        let started = Instant::now();
        let result = warm.and_then(|()| device.matvec(format, w, rows, cols, x, y));
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let output = floats(device.bytes(y))[..rows].to_vec();
        for buffer in [w, x, y] {
            device.free(buffer);
        }
        result.map(|()| (output, ms))
    };
    let (output, kernel_ms) = match run(device) {
        Ok(ran) => ran,
        Err(error) => return case(false, json!({ "error": error.to_string() })),
    };

    let mut worst = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut passed = true;
    for ((got, want), size) in output.iter().zip(&expected).zip(&magnitude) {
        let error = (f64::from(*got) - f64::from(*want)).abs();
        let bound = TOLERANCE * f64::from(*size) + 1e-30;
        if !got.is_finite() || error > bound {
            passed = false;
        }
        max_abs = max_abs.max(error);
        if *size > 0.0 {
            worst = worst.max(error / f64::from(*size));
        }
    }
    case(
        passed,
        json!({
            "max_abs_error": max_abs,
            "max_error_over_bound_scale": worst,
            "kernel_ms": kernel_ms,
            "reference_ms": reference_ms,
        }),
    )
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use llisp_runtime::metal::Metal;

    use super::*;

    #[test]
    fn every_metal_kernel_matches_the_reference() {
        let mut device = Metal::new().expect("this Mac has a Metal device");
        let report = run(&mut device, "test");
        assert!(report.passed, "{:#}", report.results);
    }

    #[test]
    fn the_suite_notices_a_wrong_answer() {
        // A device whose kernel reads the nibbles in the wrong order must
        // fail, or passing means nothing.
        struct Swapped(Metal);
        impl DeviceLayer for Swapped {
            fn name(&self) -> String {
                self.0.name()
            }
            fn alloc(&mut self, bytes: usize) -> llisp_engine::Result<llisp_runtime::Buffer> {
                self.0.alloc(bytes)
            }
            fn free(&mut self, buffer: llisp_runtime::Buffer) {
                self.0.free(buffer)
            }
            fn bytes(&self, buffer: llisp_runtime::Buffer) -> &[u8] {
                self.0.bytes(buffer)
            }
            fn bytes_mut(&mut self, buffer: llisp_runtime::Buffer) -> &mut [u8] {
                self.0.bytes_mut(buffer)
            }
            fn matvec(
                &mut self,
                format: WeightFormat,
                weights: llisp_runtime::Buffer,
                rows: usize,
                cols: usize,
                input: llisp_runtime::Buffer,
                output: llisp_runtime::Buffer,
            ) -> llisp_engine::Result<()> {
                // A copy with the two nibbles of every byte swapped, which
                // scrambles codes and scales in every format.
                let mut wrong = self.0.bytes(weights).to_vec();
                for codes in &mut wrong {
                    *codes = codes.rotate_left(4);
                }
                let swapped = self.0.alloc(wrong.len())?;
                self.0.bytes_mut(swapped).copy_from_slice(&wrong);
                let result = self.0.matvec(format, swapped, rows, cols, input, output);
                self.0.free(swapped);
                result
            }
        }
        let mut device = Swapped(Metal::new().expect("this Mac has a Metal device"));
        let report = run(&mut device, "test");
        let cases = report.results["cases"].as_array().unwrap();
        assert!(cases.iter().all(|case| case["passed"] == false));
    }

    #[test]
    fn sizes_the_kernel_cannot_trust_are_refused() {
        let mut device = Metal::new().expect("this Mac has a Metal device");
        let small = device.alloc(18).unwrap();
        let vector = device.alloc(32 * 4).unwrap();
        // Columns not a multiple of a block, and weights too short for 2 rows.
        let q4_0 = WeightFormat::Q4_0;
        assert!(device.matvec(q4_0, small, 1, 33, vector, vector).is_err());
        assert!(device.matvec(q4_0, small, 2, 32, vector, vector).is_err());
        assert!(device.matvec(q4_0, small, 1, 32, vector, vector).is_ok());
    }
}
