//! Model tensors: does each kernel decode a real model file's own tensors
//! as the reference does, and how much of the file has a kernel at all?
//!
//! Kernel correctness runs on generated weights. This runs on a GGUF file:
//! for every tensor whose type has a kernel it takes whole matrices out of
//! the file, bit for bit, multiplies each by a fixed vector on the device,
//! and holds the result to [`crate::reference::matvec`] by the rule the
//! kernel suite uses. A real file holds what a real quantizer wrote, which
//! generated data only approximates.
//!
//! # Which axis is which
//!
//! A GGUF tensor lists its dimensions in ggml's order, `ne[0]` first, and
//! `gguf.cpp` lays the data out with `ne[0]` innermost: `nb[1] = type_size *
//! (ne[0] / blck_size)` and `nb[2] = nb[1] * ne[1]`. So `ne[0]` values, a
//! whole number of blocks, are one contiguous run; `ne[1]` of those follow
//! one another; and that is repeated `ne[2]` times.
//!
//! What the three mean is fixed by the operation the expert tensors go
//! through, `ggml_mul_mat_id_ext` (`ggml.c`, and its forward pass in
//! `ggml-cpu/ggml-cpu.c`, of llama.cpp at commit
//! `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`):
//!
//! ```c
//! GGML_ASSERT(as->ne[3] == 1); // as is 3d (one matrix per expert)
//! GGML_ASSERT(as->ne[0] == b->ne[0]); // can_mul_mat
//! const int64_t ne[4] = { as->ne[1], ids->ne[0], b->ne[2], 1 };
//! const int n_as  = ne02;       // n_expert
//! const char * src0_cur = (const char *) src0->data + cur_a * nb02;
//! vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
//! ```
//!
//! `ne[0]` is the length of the input vector, so it is the columns: one
//! `vec_dot` over `ne00` values makes one output value. `ne[1]` is the
//! length of the output, so it is the rows, `nb01` bytes apart. `ne[2]` is
//! the expert, and expert `e` is the `nb02` bytes at `e * nb02`: `rows`
//! rows of `cols` weights with no padding, which is exactly what a matvec
//! kernel takes. A tensor with two dimensions is one such matrix
//! (`ggml_mul_mat` makes the same two demands of `ne[0]` and `ne[1]`).
//!
//! Agreement between kernel and reference cannot show any of this: both
//! would agree on a transposed reading too. The reading above rests on the
//! source, and each tensor is only checked for what the file can confirm,
//! that `experts * rows * cols / block` blocks is the tensor's whole size.
//!
//! # What a pass does not cover
//!
//! The comparison is of decoded weights times a vector, which is the
//! kernel's whole job and not the model's whole operation. llama.cpp's
//! graph (`build_lora_mm_id` in `src/llama-graph.cpp`) hands
//! `ggml_mul_mat_id_ext` a weight scale and an input scale with the
//! tensor, and ggml refuses to multiply an NVFP4 tensor without the weight
//! scale (`ggml_needs_scale`). None of that is applied here. The report
//! lists the tensors found beside each one checked, and a `.scale` of one
//! float per expert is among them when the file has one. Where a file has
//! it, expect block scales far from the size of a weight (hundreds, in
//! Q2_0): the decoded values are presumably the weights only after that
//! scale, which this suite does not show either way.
//!
//! The `data` of each tensor describes the matrices checked, not the whole
//! tensor.

use std::{
    fs::File,
    io::Read,
    path::Path,
    time::{Duration, Instant},
};

use llisp_runtime::{
    DeviceLayer, WeightFormat,
    device::{floats, floats_mut},
    gguf::{Gguf, GgufError, TensorInfo},
};
use serde_json::{Value, json};

use crate::{Report, Stamp, Suite, reference};

/// Allowed error, as a fraction of the sum of the absolute terms of a row.
/// The same bound as the kernel suite's, which says why it is this.
const TOLERANCE: f64 = 1e-5;

const GIB: f64 = (1u64 << 30) as f64;

/// A small deterministic generator, so every run uses the same input. The
/// kernel suite's, repeated here because that one is private to it.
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

/// How a tensor's bytes divide into matrices a kernel can take. See the
/// module documentation for where each axis comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    /// `ne[0]`: the length of the input vector.
    cols: usize,
    /// `ne[1]`: the length of the output vector.
    rows: usize,
    /// `ne[2]`: how many such matrices follow one another.
    experts: usize,
    /// Bytes in one matrix.
    expert_bytes: usize,
}

fn layout(tensor: &TensorInfo, format: WeightFormat) -> Result<Layout, String> {
    if tensor.dim(3) != 1 {
        return Err(format!(
            "{} dimensions: no kernel takes a tensor past one matrix per expert",
            tensor.dims.len()
        ));
    }
    let size = |axis: usize| {
        usize::try_from(tensor.dim(axis)).map_err(|_| "a dimension is too large".to_string())
    };
    let (cols, rows, experts) = (size(0)?, size(1)?, size(2)?);
    if cols == 0 || rows == 0 || experts == 0 {
        return Err("the tensor is empty".to_string());
    }
    if !cols.is_multiple_of(format.block_values()) {
        return Err(format!(
            "a row of {cols} weights is not whole blocks of {}",
            format.block_values()
        ));
    }
    let expert_bytes = format.bytes(rows, cols);
    // The one thing the file itself can confirm about the reading.
    if (expert_bytes as u64).checked_mul(experts as u64) != Some(tensor.bytes) {
        return Err(format!(
            "{experts} matrices of {expert_bytes} bytes are not the tensor's {} bytes",
            tensor.bytes
        ));
    }
    Ok(Layout {
        cols,
        rows,
        experts,
        expert_bytes,
    })
}

/// The matrices of a tensor that are checked: the first and the last.
fn experts_to_check(experts: usize) -> Vec<usize> {
    let mut checked = vec![0];
    if experts > 1 {
        checked.push(experts - 1);
    }
    checked
}

/// Open a GGUF file and run the evaluation on it.
pub fn run(device: &mut dyn DeviceLayer, build: &str, path: &Path) -> Result<Report, GgufError> {
    let gguf = Gguf::open(path)?;
    let model_hash = header_hash(&gguf)?;
    Ok(run_on(device, build, &gguf, &model_hash))
}

/// Run the evaluation on an open file.
///
/// It passes when the file has at least one tensor with a kernel and every
/// such tensor matched the reference on every matrix checked. A file with
/// nothing to check does not pass: nothing was shown.
pub fn run_on(device: &mut dyn DeviceLayer, build: &str, gguf: &Gguf, model_hash: &str) -> Report {
    let mut tensors = Vec::new();
    for tensor in &gguf.tensors {
        if let Some(format) = tensor.format() {
            tensors.push(check_tensor(device, gguf, tensor, format));
        }
    }
    let passed = !tensors.is_empty() && tensors.iter().all(|tensor| tensor["passed"] == true);
    let metadata = |key: &str| gguf.string(key).map(str::to_string);
    Report {
        suite: Suite::ModelTensors,
        stamp: Stamp {
            device: device.name(),
            build: build.to_string(),
            model_hash: model_hash.to_string(),
        },
        passed,
        results: json!({
            "tolerance": TOLERANCE,
            "file": {
                "name": gguf.path().file_name().map(|name| name.to_string_lossy()),
                "version": gguf.version,
                "alignment": gguf.alignment,
                "data_start": gguf.data_start,
                "architecture": metadata("general.architecture"),
                "model": metadata("general.name"),
            },
            "summary": summary(gguf),
            "tensors": tensors,
        }),
    }
}

/// A cheap identity for the file: FNV-1a over its header region, which
/// names every tensor with its shape, type and place, and the file's size.
/// It is not a hash of the weights; that would mean reading all of them.
fn header_hash(gguf: &Gguf) -> Result<String, GgufError> {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut header = File::open(gguf.path())?.take(gguf.data_start);
    let mut chunk = [0u8; 1 << 16];
    loop {
        let read = header.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        for byte in &chunk[..read] {
            hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    Ok(format!(
        "fnv1a64-header:{hash:016x}+{}-bytes",
        gguf.file_bytes
    ))
}

/// What share of the file the runtime can decode: tensors and bytes with a
/// kernel against the totals, and the same by tensor type, largest first.
/// Bytes are tensor data, without the padding between tensors.
pub fn summary(gguf: &Gguf) -> Value {
    // (type name, type number, has a kernel, tensors, bytes)
    let mut by_format: Vec<(&str, u32, bool, u64, u64)> = Vec::new();
    for tensor in &gguf.tensors {
        let kind = tensor.kind;
        match by_format.iter_mut().find(|row| row.1 == kind.number) {
            Some(row) => {
                row.3 += 1;
                row.4 += tensor.bytes;
            }
            None => by_format.push((
                kind.name,
                kind.number,
                kind.format().is_some(),
                1,
                tensor.bytes,
            )),
        }
    }
    by_format.sort_by(|a, b| b.4.cmp(&a.4).then(a.1.cmp(&b.1)));

    let total_tensors = gguf.tensors.len() as u64;
    let total_bytes: u64 = gguf.tensors.iter().map(|tensor| tensor.bytes).sum();
    let with = |kernel: bool| {
        let rows = by_format.iter().filter(move |row| row.2 == kernel);
        let tensors: u64 = rows.clone().map(|row| row.3).sum();
        let bytes: u64 = rows.map(|row| row.4).sum();
        json!({
            "tensors": tensors,
            "bytes": bytes,
            "gib": bytes as f64 / GIB,
            "share_of_tensors": share(tensors, total_tensors),
            "share_of_bytes": share(bytes, total_bytes),
        })
    };
    let formats: Vec<Value> = by_format
        .iter()
        .map(|&(name, number, has_kernel, tensors, bytes)| {
            json!({
                "format": name,
                "type_number": number,
                "has_kernel": has_kernel,
                "tensors": tensors,
                "bytes": bytes,
                "gib": bytes as f64 / GIB,
                "share_of_bytes": share(bytes, total_bytes),
            })
        })
        .collect();
    json!({
        "total": {
            "tensors": total_tensors,
            "bytes": total_bytes,
            "gib": total_bytes as f64 / GIB,
            "file_bytes": gguf.file_bytes,
        },
        "with_kernel": with(true),
        "without_kernel": with(false),
        "by_format": formats,
    })
}

fn share(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

/// What one checked matrix came to.
struct Checked {
    passed: bool,
    max_abs_error: f64,
    /// The worst error as a fraction of its row's magnitude: what
    /// [`TOLERANCE`] bounds.
    worst: f64,
    read: Duration,
    kernel: Duration,
    reference: Duration,
}

fn check_tensor(
    device: &mut dyn DeviceLayer,
    gguf: &Gguf,
    tensor: &TensorInfo,
    format: WeightFormat,
) -> Value {
    let mut result = json!({
        "name": tensor.name,
        "format": format.name(),
        "dims": tensor.dims,
        "bytes": tensor.bytes,
        "passed": false,
    });
    let mut add = |detail: Value| {
        let fields = detail.as_object().cloned().unwrap_or_default();
        result.as_object_mut().expect("an object").extend(fields);
    };

    let shape = match layout(tensor, format) {
        Ok(shape) => shape,
        Err(why) => {
            add(json!({ "error": why }));
            return result;
        }
    };
    let experts = experts_to_check(shape.experts);
    add(json!({
        "rows": shape.rows,
        "cols": shape.cols,
        "experts": shape.experts,
        "experts_checked": experts,
        "beside": beside(gguf, tensor),
    }));

    // One input for every matrix of this shape, in every file.
    let mut random = Lcg(0x5eed ^ ((shape.rows as u64) << 32) ^ shape.cols as u64);
    let input: Vec<f32> = (0..shape.cols).map(|_| random.next()).collect();

    let mut scan = Scan::new(format);
    let mut checks = Vec::new();
    for &expert in &experts {
        match check_expert(
            device, gguf, tensor, format, shape, expert, &input, &mut scan,
        ) {
            Ok(checked) => checks.push(checked),
            Err(why) => {
                add(json!({ "error": format!("expert {expert}: {why}") }));
                return result;
            }
        }
    }

    let count = checks.len().max(1) as f64;
    let mean_ms = |time: fn(&Checked) -> Duration| {
        checks.iter().map(|c| time(c).as_secs_f64()).sum::<f64>() * 1e3 / count
    };
    add(json!({
        "passed": checks.iter().all(|checked| checked.passed),
        "max_abs_error": checks.iter().map(|c| c.max_abs_error).fold(0.0, f64::max),
        "max_error_over_bound_scale": checks.iter().map(|c| c.worst).fold(0.0, f64::max),
        // Each a mean over the matrices checked. The kernel's is its second
        // run on the matrix, as in the kernel suite.
        "kernel_ms": mean_ms(|c| c.kernel),
        "reference_ms": mean_ms(|c| c.reference),
        "read_ms": mean_ms(|c| c.read),
        "data": scan.report(),
    }));
    result
}

/// One matrix of one tensor: from the file into a device buffer, through
/// the kernel, and against the reference. The buffers hold this matrix
/// only, and are freed before returning.
#[allow(clippy::too_many_arguments)]
fn check_expert(
    device: &mut dyn DeviceLayer,
    gguf: &Gguf,
    tensor: &TensorInfo,
    format: WeightFormat,
    shape: Layout,
    expert: usize,
    input: &[f32],
    scan: &mut Scan,
) -> Result<Checked, String> {
    let Layout {
        rows,
        cols,
        expert_bytes,
        ..
    } = shape;
    let mut buffers = Vec::new();
    let mut ran = || -> Result<Checked, String> {
        let mut alloc = |bytes: usize| {
            let buffer = device.alloc(bytes).map_err(|error| error.to_string())?;
            buffers.push(buffer);
            Ok::<_, String>(buffer)
        };
        let w = alloc(expert_bytes)?;
        let x = alloc(std::mem::size_of_val(input))?;
        let y = alloc(rows * size_of::<f32>())?;

        // Straight from the file into the memory the kernel reads.
        let started = Instant::now();
        let offset = expert as u64 * expert_bytes as u64;
        gguf.read_at(tensor, offset, &mut device.bytes_mut(w)[..expert_bytes])
            .map_err(|error| error.to_string())?;
        let read = started.elapsed();
        floats_mut(device.bytes_mut(x))[..cols].copy_from_slice(input);

        // The reference works from the same bytes the kernel will.
        let weights = &device.bytes(w)[..expert_bytes];
        scan.add(weights);
        let started = Instant::now();
        let (expected, magnitude) = reference::matvec(format, weights, rows, cols, input);
        let reference = started.elapsed();

        // Once to warm up, then timed. The output starts as NaN, so a row
        // the kernel never writes is seen.
        device
            .matvec(format, w, rows, cols, x, y)
            .map_err(|error| error.to_string())?;
        floats_mut(device.bytes_mut(y)).fill(f32::NAN);
        let started = Instant::now();
        device
            .matvec(format, w, rows, cols, x, y)
            .map_err(|error| error.to_string())?;
        let kernel = started.elapsed();
        let output = &floats(device.bytes(y))[..rows];

        // The kernel suite's rule, to the letter.
        let mut checked = Checked {
            passed: true,
            max_abs_error: 0.0,
            worst: 0.0,
            read,
            kernel,
            reference,
        };
        for ((got, want), size) in output.iter().zip(&expected).zip(&magnitude) {
            let error = (f64::from(*got) - f64::from(*want)).abs();
            let bound = TOLERANCE * f64::from(*size) + 1e-30;
            if !got.is_finite() || error > bound {
                checked.passed = false;
            }
            checked.max_abs_error = checked.max_abs_error.max(error);
            if *size > 0.0 {
                checked.worst = checked.worst.max(error / f64::from(*size));
            }
        }
        Ok(checked)
    };
    let result = ran();
    for buffer in buffers {
        device.free(buffer);
    }
    result
}

/// The other tensors of the same layer part: those whose names start as
/// this one's does up to its last dot. Beside `blk.0.ffn_down_exps.weight`
/// that is every other `blk.0.ffn_down_exps.*` and `blk.0.ffn_down_exps_*`.
/// A scale that goes with the weights would be among them.
fn beside(gguf: &Gguf, tensor: &TensorInfo) -> Vec<Value> {
    let Some((stem, _)) = tensor.name.rsplit_once('.') else {
        return Vec::new();
    };
    gguf.tensors
        .iter()
        .filter(|other| other.name != tensor.name)
        .filter(|other| {
            other
                .name
                .strip_prefix(stem)
                .is_some_and(|rest| rest.starts_with(['.', '_']))
        })
        .map(|other| json!({ "name": other.name, "format": other.kind.name, "dims": other.dims }))
        .collect()
}

/// What the checked matrices of one tensor hold, read off the raw blocks:
/// the things generated test data may not have.
struct Scan {
    format: WeightFormat,
    blocks: u64,
    /// Blocks whose every weight decodes to zero.
    zero_blocks: u64,
    /// Weights that decode to an infinity or NaN.
    non_finite_weights: u64,
    /// How often each code appears: 4 codes for Q2_0, 16 for the others.
    codes: Vec<u64>,
    scales: u64,
    /// Scales that decode to zero.
    zero_scales: u64,
    /// Q2_0 scales below zero. The other formats' scales have no sign.
    negative_scales: u64,
    /// Scales with a pattern the format sets apart: an infinite or NaN half
    /// in Q2_0, exponent byte 255 in MXFP4, and `0x7f` or a set top bit in
    /// NVFP4.
    special_scales: u64,
    /// Q2_0 scales that are subnormal halves.
    subnormal_scales: u64,
    /// The smallest and largest magnitude of a scale that is neither zero
    /// nor special, as the weight a code of 1.0 stands for.
    smallest: f64,
    largest: f64,
}

impl Scan {
    fn new(format: WeightFormat) -> Scan {
        let codes = match format {
            WeightFormat::Q2_0 => 4,
            WeightFormat::Q4_0 | WeightFormat::Nvfp4 | WeightFormat::Mxfp4 => 16,
        };
        Scan {
            format,
            blocks: 0,
            zero_blocks: 0,
            non_finite_weights: 0,
            codes: vec![0; codes],
            scales: 0,
            zero_scales: 0,
            negative_scales: 0,
            special_scales: 0,
            subnormal_scales: 0,
            smallest: f64::INFINITY,
            largest: 0.0,
        }
    }

    fn scale(&mut self, value: f64, special: bool) {
        self.scales += 1;
        if special {
            self.special_scales += 1;
        } else if value == 0.0 {
            self.zero_scales += 1;
        } else {
            self.smallest = self.smallest.min(value.abs());
            self.largest = self.largest.max(value.abs());
        }
        if value < 0.0 {
            self.negative_scales += 1;
        }
    }

    fn add(&mut self, weights: &[u8]) {
        for block in weights.chunks_exact(self.format.block_bytes()) {
            self.blocks += 1;
            let decoded = reference::dequantize(self.format, block);
            if decoded.iter().all(|weight| *weight == 0.0) {
                self.zero_blocks += 1;
            }
            self.non_finite_weights += decoded.iter().filter(|w| !w.is_finite()).count() as u64;

            let codes = match self.format {
                WeightFormat::Q4_0 | WeightFormat::Q2_0 => {
                    let bits = u16::from_le_bytes([block[0], block[1]]);
                    let d = reference::f16_to_f32(bits);
                    if d.is_subnormal() {
                        self.subnormal_scales += 1;
                    }
                    self.scale(f64::from(d), !d.is_finite());
                    &block[2..]
                }
                WeightFormat::Mxfp4 => {
                    // 2^(e - 127); the reference's half goes with doubled
                    // codes.
                    let scale = 2.0 * f64::from(reference::e8m0_to_f32_half(block[0]));
                    self.scale(scale, block[0] == 255);
                    &block[1..]
                }
                WeightFormat::Nvfp4 => {
                    for &byte in &block[..4] {
                        let scale = 2.0 * f64::from(reference::ue4m3_to_f32(byte));
                        self.scale(scale, byte == 0x7f || byte & 0x80 != 0);
                    }
                    &block[4..]
                }
            };
            for &byte in codes {
                if self.format == WeightFormat::Q2_0 {
                    for shift in [0, 2, 4, 6] {
                        self.codes[usize::from((byte >> shift) & 3)] += 1;
                    }
                } else {
                    self.codes[usize::from(byte & 0xf)] += 1;
                    self.codes[usize::from(byte >> 4)] += 1;
                }
            }
        }
    }

    fn report(&self) -> Value {
        let seen = self.smallest.is_finite();
        json!({
            "blocks": self.blocks,
            "zero_blocks": self.zero_blocks,
            "non_finite_weights": self.non_finite_weights,
            "code_counts": self.codes,
            "scales": self.scales,
            "zero_scales": self.zero_scales,
            "negative_scales": self.negative_scales,
            "special_scales": self.special_scales,
            "subnormal_scales": self.subnormal_scales,
            "smallest_scale": seen.then_some(self.smallest),
            "largest_scale": seen.then_some(self.largest),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use super::*;

    /// A tensor for a test file: name, dimensions, type number, data.
    type Entry<'a> = (&'a str, &'a [u64], u32, Vec<u8>);

    /// A GGUF file with no metadata, in a directory of its own under the
    /// system's temporary directory, removed when dropped.
    struct TestFile(PathBuf);

    impl TestFile {
        fn new(test: &str, tensors: &[Entry<'_>]) -> TestFile {
            fn string(out: &mut Vec<u8>, value: &str) {
                out.extend((value.len() as u64).to_le_bytes());
                out.extend(value.as_bytes());
            }
            fn pad(out: &mut Vec<u8>) {
                out.resize(out.len().next_multiple_of(32), 0);
            }
            let mut out = b"GGUF".to_vec();
            out.extend(3u32.to_le_bytes());
            out.extend((tensors.len() as u64).to_le_bytes());
            out.extend(0u64.to_le_bytes());
            let mut offset = 0u64;
            for (name, dims, kind, data) in tensors {
                string(&mut out, name);
                out.extend((dims.len() as u32).to_le_bytes());
                for dim in *dims {
                    out.extend(dim.to_le_bytes());
                }
                out.extend(kind.to_le_bytes());
                out.extend(offset.to_le_bytes());
                offset += (data.len() as u64).next_multiple_of(32);
            }
            for (.., data) in tensors {
                pad(&mut out);
                out.extend(data);
            }
            let dir =
                std::env::temp_dir().join(format!("llisp-model-{}-{test}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("model.gguf");
            fs::write(&path, out).unwrap();
            TestFile(path)
        }

        fn open(&self) -> Gguf {
            Gguf::open(&self.0).unwrap()
        }
    }

    impl Drop for TestFile {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(self.0.parent().unwrap());
        }
    }

    /// `experts` matrices of `rows` by `cols`, each quantized on its own,
    /// so the tensor is the matrices one after another.
    fn experts(
        format: WeightFormat,
        seed: u64,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Vec<Vec<u8>> {
        let mut random = Lcg(seed);
        (0..experts)
            .map(|expert| {
                let values: Vec<f32> = (0..rows * cols)
                    .map(|_| random.next() * (expert + 1) as f32)
                    .collect();
                reference::quantize(format, &values)
            })
            .collect()
    }

    #[test]
    fn the_summary_counts_tensors_and_bytes_by_format() {
        let file = TestFile::new(
            "summary",
            &[
                ("a", &[64, 2, 3], 42, vec![0; 6 * 18]),
                ("b", &[64, 2], 42, vec![0; 2 * 18]),
                ("c", &[256, 4], 10, vec![0; 4 * 84]),
                ("d", &[10], 0, vec![0; 40]),
                ("e", &[32], 39, vec![0; 17]),
            ],
        );
        let summary = summary(&file.open());
        assert_eq!(summary["total"]["tensors"], 5);
        assert_eq!(summary["total"]["bytes"], 108 + 36 + 336 + 40 + 17);
        assert_eq!(summary["with_kernel"]["tensors"], 3);
        assert_eq!(summary["with_kernel"]["bytes"], 108 + 36 + 17);
        assert_eq!(summary["without_kernel"]["tensors"], 2);
        assert_eq!(summary["without_kernel"]["bytes"], 336 + 40);
        // Largest first.
        let formats: Vec<(&str, bool, u64, u64)> = summary["by_format"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["format"].as_str().unwrap(),
                    row["has_kernel"].as_bool().unwrap(),
                    row["tensors"].as_u64().unwrap(),
                    row["bytes"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            formats,
            [
                ("q2_K", false, 1, 336),
                ("q2_0", true, 2, 144),
                ("f32", false, 1, 40),
                ("mxfp4", true, 1, 17),
            ]
        );
    }

    #[test]
    fn a_tensor_divides_into_experts_of_rows_of_blocks() {
        let file = TestFile::new(
            "layout",
            &[
                ("exps", &[128, 3, 5], 42, vec![0; 5 * 3 * 2 * 18]),
                ("matrix", &[64, 7], 40, vec![0; 7 * 36]),
                ("vector", &[96], 39, vec![0; 3 * 17]),
                ("deep", &[32, 2, 2, 2], 39, vec![0; 8 * 17]),
            ],
        );
        let gguf = file.open();
        let shape = |name: &str| {
            let tensor = gguf.tensor(name).unwrap();
            layout(tensor, tensor.format().unwrap())
        };
        assert_eq!(
            shape("exps"),
            Ok(Layout {
                cols: 128,
                rows: 3,
                experts: 5,
                expert_bytes: 108
            })
        );
        assert_eq!(
            shape("matrix"),
            Ok(Layout {
                cols: 64,
                rows: 7,
                experts: 1,
                expert_bytes: 252
            })
        );
        assert_eq!(
            shape("vector"),
            Ok(Layout {
                cols: 96,
                rows: 1,
                experts: 1,
                expert_bytes: 51
            })
        );
        assert!(shape("deep").is_err());

        assert_eq!(experts_to_check(1), [0]);
        assert_eq!(experts_to_check(2), [0, 1]);
        assert_eq!(experts_to_check(128), [0, 127]);
    }

    #[test]
    fn the_scan_reads_scales_and_codes_off_the_blocks() {
        // Q2_0: a block of d = 1 with every code once per byte, an all-zero
        // block by its codes, one by its scale, a negative scale, and an
        // infinite one.
        let mut scan = Scan::new(WeightFormat::Q2_0);
        let block = |d: [u8; 2], codes: u8| [d.to_vec(), vec![codes; 16]].concat();
        let blocks = [
            block([0x00, 0x3C], 0xE4),
            block([0x00, 0x40], 0x55),
            block([0x00, 0x00], 0xFF),
            block([0x00, 0xB8], 0xAA),
            block([0x00, 0x7C], 0xAA),
        ]
        .concat();
        scan.add(&blocks);
        assert_eq!(scan.blocks, 5);
        assert_eq!(scan.zero_blocks, 2);
        assert_eq!(scan.codes, [16, 16 + 64, 16 + 128, 16 + 64]);
        assert_eq!((scan.scales, scan.zero_scales), (5, 1));
        assert_eq!((scan.negative_scales, scan.special_scales), (1, 1));
        assert_eq!(scan.non_finite_weights, 64);
        assert_eq!((scan.smallest, scan.largest), (0.5, 2.0));

        // NVFP4: scales 1, 0, the NaN pattern and one with its top bit set.
        let mut scan = Scan::new(WeightFormat::Nvfp4);
        scan.add(&[vec![0x38, 0x00, 0x7F, 0xB8], vec![0x21; 32]].concat());
        assert_eq!(
            (scan.scales, scan.zero_scales, scan.special_scales),
            (4, 1, 2)
        );
        assert_eq!((scan.smallest, scan.largest), (1.0, 1.0));
        assert_eq!((scan.codes[1], scan.codes[2]), (32, 32));
        assert_eq!(scan.zero_blocks, 0);

        // MXFP4: 2^-1, and a block of zero codes.
        let mut scan = Scan::new(WeightFormat::Mxfp4);
        scan.add(&[vec![126], vec![0x80; 16]].concat());
        assert_eq!((scan.zero_blocks, scan.special_scales), (1, 0));
        assert_eq!((scan.smallest, scan.largest), (0.5, 0.5));
    }

    #[cfg(target_os = "macos")]
    mod on_metal {
        use llisp_runtime::{Buffer, metal::Metal};

        use super::*;

        /// A device that does what `Metal` does, keeps the weights of every
        /// matvec it is asked for, and can be told to swap the two nibbles
        /// of every byte first, as a kernel reading them in the wrong order
        /// would.
        struct Watched {
            metal: Metal,
            swapped: bool,
            seen: Vec<Vec<u8>>,
            /// The most buffers allocated at once.
            live: usize,
            most: usize,
        }

        impl Watched {
            fn new(swapped: bool) -> Watched {
                Watched {
                    metal: Metal::new().expect("this Mac has a Metal device"),
                    swapped,
                    seen: Vec::new(),
                    live: 0,
                    most: 0,
                }
            }
        }

        impl DeviceLayer for Watched {
            fn name(&self) -> String {
                self.metal.name()
            }
            fn alloc(&mut self, bytes: usize) -> llisp_engine::Result<Buffer> {
                self.live += 1;
                self.most = self.most.max(self.live);
                self.metal.alloc(bytes)
            }
            fn free(&mut self, buffer: Buffer) {
                self.live -= 1;
                self.metal.free(buffer)
            }
            fn bytes(&self, buffer: Buffer) -> &[u8] {
                self.metal.bytes(buffer)
            }
            fn bytes_mut(&mut self, buffer: Buffer) -> &mut [u8] {
                self.metal.bytes_mut(buffer)
            }
            fn matvec(
                &mut self,
                format: WeightFormat,
                weights: Buffer,
                rows: usize,
                cols: usize,
                input: Buffer,
                output: Buffer,
            ) -> llisp_engine::Result<()> {
                let mut copy = self.metal.bytes(weights).to_vec();
                self.seen.push(copy.clone());
                if !self.swapped {
                    return self
                        .metal
                        .matvec(format, weights, rows, cols, input, output);
                }
                for codes in &mut copy {
                    *codes = codes.rotate_left(4);
                }
                let wrong = self.metal.alloc(copy.len())?;
                self.metal.bytes_mut(wrong).copy_from_slice(&copy);
                let result = self.metal.matvec(format, wrong, rows, cols, input, output);
                self.metal.free(wrong);
                result
            }
        }

        /// A file shaped like the real one, small: expert tensors in three
        /// formats, a matrix on its own, and tensors with no kernel.
        fn model(test: &str) -> (TestFile, Vec<Vec<u8>>) {
            let q2 = experts(WeightFormat::Q2_0, 1, 5, 6, 128);
            let nv = experts(WeightFormat::Nvfp4, 2, 3, 4, 64);
            let mx = experts(WeightFormat::Mxfp4, 3, 2, 3, 96);
            let one = experts(WeightFormat::Q4_0, 4, 1, 5, 64);
            let file = TestFile::new(
                test,
                &[
                    ("blk.0.ffn_down_exps.weight", &[128, 6, 5], 42, q2.concat()),
                    ("blk.0.ffn_down_exps.scale", &[5], 0, vec![0; 20]),
                    ("blk.1.ffn_down_exps.weight", &[64, 4, 3], 40, nv.concat()),
                    ("blk.0.attn_q.weight", &[256, 2], 10, vec![0; 2 * 84]),
                    ("blk.2.ffn_down_exps.weight", &[96, 3, 2], 39, mx.concat()),
                    ("output.weight", &[64, 5], 2, one.concat()),
                ],
            );
            (file, q2)
        }

        #[test]
        fn every_tensor_with_a_kernel_is_checked_on_its_first_and_last_expert() {
            let (file, q2) = model("checked");
            let mut device = Watched::new(false);
            let report = run(&mut device, "test", &file.0).unwrap();
            assert!(report.passed, "{:#}", report.results);
            assert_eq!(report.suite, Suite::ModelTensors);
            assert!(report.stamp.model_hash.starts_with("fnv1a64-header:"));

            let tensors = report.results["tensors"].as_array().unwrap();
            let listed: Vec<(&str, &str, Value)> = tensors
                .iter()
                .map(|tensor| {
                    (
                        tensor["name"].as_str().unwrap(),
                        tensor["format"].as_str().unwrap(),
                        tensor["experts_checked"].clone(),
                    )
                })
                .collect();
            assert_eq!(
                listed,
                [
                    ("blk.0.ffn_down_exps.weight", "q2_0", json!([0, 4])),
                    ("blk.1.ffn_down_exps.weight", "nvfp4", json!([0, 2])),
                    ("blk.2.ffn_down_exps.weight", "mxfp4", json!([0, 1])),
                    ("output.weight", "q4_0", json!([0])),
                ]
            );
            let first = &tensors[0];
            assert_eq!(first["rows"], 6);
            assert_eq!(first["cols"], 128);
            assert_eq!(first["experts"], 5);
            assert_eq!(first["data"]["blocks"], 2 * 6 * 2);
            assert_eq!(first["beside"][0]["name"], "blk.0.ffn_down_exps.scale");
            assert_eq!(tensors[1]["beside"], json!([]));
            assert_eq!(report.results["summary"]["with_kernel"]["tensors"], 4);
            assert_eq!(report.results["summary"]["total"]["tensors"], 6);

            // The kernel was given whole experts, bit for bit: the first
            // and the last of the five, each twice (a warm-up and a run),
            // and nothing from the three between.
            assert_eq!(device.seen[0], q2[0]);
            assert_eq!(device.seen[1], q2[0]);
            assert_eq!(device.seen[2], q2[4]);
            assert_eq!(device.seen[3], q2[4]);
            assert_eq!(device.seen.len(), 2 * (2 + 2 + 2 + 1));
            // One matrix, one input and one output at a time, all freed.
            assert_eq!((device.most, device.live), (3, 0));
        }

        #[test]
        fn a_kernel_that_misreads_the_file_fails_every_tensor() {
            let (file, _) = model("misread");
            let mut device = Watched::new(true);
            let report = run(&mut device, "test", &file.0).unwrap();
            assert!(!report.passed);
            let tensors = report.results["tensors"].as_array().unwrap();
            assert_eq!(tensors.len(), 4);
            assert!(tensors.iter().all(|tensor| tensor["passed"] == false));
        }

        #[test]
        fn a_file_with_nothing_to_check_does_not_pass() {
            let file = TestFile::new("nothing", &[("a", &[4], 0, vec![0; 16])]);
            let mut device = Watched::new(false);
            let report = run(&mut device, "test", &file.0).unwrap();
            assert!(!report.passed);
            assert_eq!(report.results["tensors"], json!([]));
            assert_eq!(report.results["summary"]["with_kernel"]["tensors"], 0);

            assert!(run(&mut device, "test", Path::new("no-such-file.gguf")).is_err());
        }
    }
}
