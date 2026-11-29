//! The device the model's heavy arithmetic runs on, for Apple silicon.
//!
//! Almost all of a position's work is matrix-vector products over weights
//! that stay in the formats the file stores them in. Those run here, in
//! kernels compiled from `kernels/gpu/` when the device opens. A
//! [`Batch`] encodes any number of kernel runs into one command buffer, so
//! products that feed one another never come back to the processor in
//! between.
//!
//! Weights are not copied. A [`Weights`] is a view of the mapped model
//! file, which the kernel and the processor both read in place, and which
//! the system may page out and back in.
//!
//! Fast math is off: it is Metal's default, and it changes results enough
//! to make a comparison with a reference meaningless.

use std::{collections::HashMap, ffi::c_void, ptr::NonNull, sync::Arc};

use llisp_engine::{EngineError, Result};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLMathFloatingPointFunctions,
    MTLMathMode, MTLResourceOptions, MTLSize,
};

use crate::quant::Format;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// Threads in one SIMD group, which every matvec kernel is written for.
const LANES: usize = 32;

/// What every kernel's source starts with.
const COMMON: &str = include_str!("../kernels/gpu/common.metal");

/// The matvec kernel for each weight format that has one: the format, its
/// source file and the kernel's name in it.
const MATVEC: &[(Format, &str, &str)] = &[
    (
        Format::Q8_0,
        include_str!("../kernels/gpu/q8_0.metal"),
        "matvec_q8_0",
    ),
    (
        Format::F16,
        include_str!("../kernels/gpu/f16.metal"),
        "matvec_f16",
    ),
    // MATVEC-KERNELS: one line per format, added with its shader.
];

/// Kernels that are not a matvec: source and name.
const OTHER: &[(&str, &str)] = &[
    (include_str!("../kernels/gpu/moe.metal"), "situ"),
    (include_str!("../kernels/gpu/moe.metal"), "weighted_sum"),
];

/// Must match `MatvecParams` in `common.metal`.
#[repr(C)]
struct MatvecParams {
    rows: u32,
    cols: u32,
    scale: f32,
}

/// Must match `SituParams` in `moe.metal`.
#[repr(C)]
struct SituParams {
    experts: u32,
    n_ff: u32,
    beta: f32,
    linear: f32,
}

/// Must match `MixParams` in `moe.metal`.
#[repr(C)]
struct MixParams {
    experts: u32,
    width: u32,
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;

fn failed(what: &str, why: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(format!("metal: {what}: {why}"))
}

/// Memory both the processor and the kernels use: `len` floats.
pub struct Floats {
    raw: RawBuffer,
    len: usize,
}

impl Floats {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The values. Call only between batches: a batch that is still
    /// running may be writing them.
    pub fn get(&self) -> &[f32] {
        // SAFETY: shared storage, so `contents` is processor memory of at
        // least `len` floats, aligned for any type, alive with `raw`.
        unsafe { std::slice::from_raw_parts(self.raw.contents().cast::<f32>().as_ptr(), self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    fn slice_mut(&self) -> &mut [f32] {
        // SAFETY: as `get`; callers hold `&mut self`.
        unsafe {
            std::slice::from_raw_parts_mut(self.raw.contents().cast::<f32>().as_ptr(), self.len)
        }
    }

    pub fn get_mut(&mut self) -> &mut [f32] {
        self.slice_mut()
    }

    pub fn set(&mut self, values: &[f32]) {
        self.slice_mut()[..values.len()].copy_from_slice(values);
    }
}

/// A read-only view of weights that live somewhere else, such as the
/// mapped model file.
pub struct Weights {
    raw: RawBuffer,
    /// Where the weights start in `raw`: the view has to start on a page.
    skip: usize,
    len: usize,
    /// Keeps the memory under the view alive.
    _owner: Arc<dyn Send + Sync>,
}

impl Weights {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

// SAFETY: Metal's devices, queues, pipeline states and buffers may be used
// from any thread. What a buffer holds is this module's concern: `Floats`
// hands out its contents only through `&self` and `&mut self`, and a batch
// has run to completion before `run` returns.
unsafe impl Send for Floats {}
unsafe impl Sync for Floats {}
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    matvec: HashMap<Format, Pipeline>,
    other: HashMap<&'static str, Pipeline>,
}

fn compile(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
    function: &str,
) -> Result<Pipeline> {
    let options = MTLCompileOptions::new();
    options.setMathMode(MTLMathMode::Safe);
    options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
    let source = format!("{COMMON}\n{source}");
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
        .map_err(|error| failed(function, error.localizedDescription()))?;
    let entry = library
        .newFunctionWithName(&NSString::from_str(function))
        .ok_or_else(|| failed(function, "the source has no such kernel"))?;
    device
        .newComputePipelineStateWithFunction_error(&entry)
        .map_err(|error| failed(function, error.localizedDescription()))
}

impl Gpu {
    /// Open the default device and compile every kernel.
    pub fn new() -> Result<Gpu> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| failed("open", "this machine has no Metal device"))?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| failed("open", "no command queue"))?;
            let mut matvec = HashMap::new();
            for &(format, source, function) in MATVEC {
                let pipeline = compile(&device, source, function)?;
                if pipeline.threadExecutionWidth() != LANES {
                    return Err(failed(
                        function,
                        "this device's SIMD groups are not 32 wide",
                    ));
                }
                matvec.insert(format, pipeline);
            }
            let mut other = HashMap::new();
            for &(source, function) in OTHER {
                other.insert(function, compile(&device, source, function)?);
            }
            Ok(Gpu {
                device,
                queue,
                matvec,
                other,
            })
        })
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Whether weights in this format can be multiplied here.
    pub fn has(&self, format: Format) -> bool {
        self.matvec.contains_key(&format)
    }

    /// `len` floats, zeroed.
    pub fn floats(&self, len: usize) -> Result<Floats> {
        let bytes = (len * size_of::<f32>()).max(4);
        let raw = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| failed("alloc", format!("{bytes} bytes refused")))?;
        Ok(Floats { raw, len })
    }

    /// Weights copied into device memory.
    pub fn weights_from(&self, bytes: &[u8]) -> Result<Weights> {
        let len = bytes.len().max(1);
        let raw = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| failed("alloc", format!("{len} bytes refused")))?;
        // SAFETY: a fresh shared buffer of at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                raw.contents().cast::<u8>().as_ptr(),
                bytes.len(),
            );
        }
        Ok(Weights {
            raw,
            skip: 0,
            len: bytes.len(),
            _owner: Arc::new(()),
        })
    }

    /// A view of `len` bytes at `start` of a page-aligned mapping that
    /// `owner` keeps alive. Nothing is copied or read now.
    ///
    /// # Safety
    ///
    /// `base` must be the start of a mapping of at least
    /// `start + len` bytes, rounded up to whole pages, that stays mapped
    /// and unchanged for as long as `owner` lives.
    pub unsafe fn weights_in(
        &self,
        owner: Arc<dyn Send + Sync>,
        base: *const u8,
        start: usize,
        len: usize,
    ) -> Result<Weights> {
        const PAGE: usize = 16384;
        if !(base as usize).is_multiple_of(PAGE) {
            return Err(failed("view", "the mapping does not start on a page"));
        }
        let from = start / PAGE * PAGE;
        let to = (start + len).div_ceil(PAGE) * PAGE;
        // SAFETY: the caller's contract; the pointer is offset inside the
        // mapping and is not null.
        let pointer = unsafe { NonNull::new_unchecked(base.add(from).cast_mut().cast::<c_void>()) };
        // SAFETY: whole pages of a live mapping, never freed by Metal
        // (no deallocator); the kernels only read through it.
        let raw = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pointer,
                    to - from,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or_else(|| failed("view", format!("{} bytes refused", to - from)))?;
        Ok(Weights {
            raw,
            skip: start - from,
            len,
            _owner: owner,
        })
    }

    /// Starts a batch: kernel runs that execute in order, on the device,
    /// when the batch is run.
    pub fn batch(&self) -> Result<Batch<'_>> {
        let command = self
            .queue
            .commandBuffer()
            .ok_or_else(|| failed("batch", "no command buffer"))?;
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| failed("batch", "no encoder"))?;
        Ok(Batch {
            gpu: self,
            command,
            encoder,
        })
    }
}

/// Kernel runs being collected into one command buffer.
pub struct Batch<'g> {
    gpu: &'g Gpu,
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl Batch<'_> {
    /// `y[y_at..][..rows] = scale * W x[x_at..][..cols]`, where `W` is
    /// `rows` rows of `cols` weights starting `at` bytes into `weights`.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec(
        &mut self,
        format: Format,
        weights: &Weights,
        at: usize,
        rows: usize,
        cols: usize,
        scale: f32,
        x: (&Floats, usize),
        y: (&Floats, usize),
    ) -> Result<()> {
        let what = format.name();
        let Some(pipeline) = self.gpu.matvec.get(&format) else {
            return Err(EngineError::NotImplemented(
                "a Metal kernel for this weight format",
            ));
        };
        if !cols.is_multiple_of(format.block_values()) {
            return Err(failed(what, format!("{cols} columns is not whole blocks")));
        }
        let need = rows * format.row_bytes(cols);
        if at + need > weights.len || x.1 + cols > x.0.len || y.1 + rows > y.0.len {
            return Err(failed(what, "a buffer is too short for this product"));
        }
        if rows == 0 {
            return Ok(());
        }
        let params = MatvecParams {
            rows: rows as u32,
            cols: cols as u32,
            scale,
        };
        self.encoder.setComputePipelineState(pipeline);
        // SAFETY: the buffers are alive until the batch has run (the
        // command buffer retains them) and were checked to be long enough;
        // the indices match the kernels; `setBytes` copies `params` now.
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(&weights.raw), weights.skip + at, 0);
            self.encoder
                .setBuffer_offset_atIndex(Some(&x.0.raw), x.1 * size_of::<f32>(), 1);
            self.encoder
                .setBuffer_offset_atIndex(Some(&y.0.raw), y.1 * size_of::<f32>(), 2);
            self.encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast::<c_void>(),
                size_of::<MatvecParams>(),
                3,
            );
        }
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: LANES,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }

    fn flat(
        &mut self,
        kernel: &'static str,
        buffers: &[&Floats],
        params: (NonNull<c_void>, usize),
        threads: usize,
    ) {
        let pipeline = &self.gpu.other[kernel];
        self.encoder.setComputePipelineState(pipeline);
        // SAFETY: as in `matvec`.
        unsafe {
            for (index, buffer) in buffers.iter().enumerate() {
                self.encoder
                    .setBuffer_offset_atIndex(Some(&buffer.raw), 0, index);
            }
            self.encoder
                .setBytes_length_atIndex(params.0, params.1, buffers.len());
        }
        let width = pipeline.threadExecutionWidth();
        self.encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: threads.div_ceil(width) * width,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width,
                height: 1,
                depth: 1,
            },
        );
    }

    /// The expert activation: `input` is `experts` runs of gate then up,
    /// `2 * n_ff` each, and `output` receives `experts` runs of `n_ff`.
    pub fn situ(
        &mut self,
        input: &Floats,
        output: &Floats,
        experts: usize,
        n_ff: usize,
        beta: f32,
        linear: f32,
    ) -> Result<()> {
        if input.len < experts * 2 * n_ff || output.len < experts * n_ff {
            return Err(failed("situ", "a buffer is too short"));
        }
        let params = SituParams {
            experts: experts as u32,
            n_ff: n_ff as u32,
            beta,
            linear,
        };
        self.flat(
            "situ",
            &[input, output],
            (NonNull::from(&params).cast(), size_of::<SituParams>()),
            experts * n_ff,
        );
        Ok(())
    }

    /// `output[i] = sum over experts of input[expert][i] * weights[expert]`.
    pub fn weighted_sum(
        &mut self,
        input: &Floats,
        weights: &Floats,
        output: &Floats,
        experts: usize,
        width: usize,
    ) -> Result<()> {
        if input.len < experts * width || weights.len < experts || output.len < width {
            return Err(failed("weighted_sum", "a buffer is too short"));
        }
        let params = MixParams {
            experts: experts as u32,
            width: width as u32,
        };
        self.flat(
            "weighted_sum",
            &[input, weights, output],
            (NonNull::from(&params).cast(), size_of::<MixParams>()),
            width,
        );
        Ok(())
    }

    /// Runs everything collected, in order, and waits for it.
    pub fn run(self) -> Result<()> {
        self.encoder.endEncoding();
        self.command.commit();
        self.command.waitUntilCompleted();
        if self.command.status() != MTLCommandBufferStatus::Completed {
            let why = self
                .command
                .error()
                .map(|error| error.localizedDescription().to_string())
                .unwrap_or_else(|| "the command buffer did not complete".to_string());
            return Err(failed("run", why));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant;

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

    /// One format's kernel against the processor's decoder, on generated
    /// blocks: every row of a matrix, at an offset into the weights.
    pub(crate) fn check(format: Format, rows: usize, cols: usize, weights: &[u8]) {
        let gpu = Gpu::new().expect("this Mac has a Metal device");
        let row_bytes = format.row_bytes(cols);
        assert_eq!(weights.len(), (rows + 1) * row_bytes);
        let w = gpu.weights_from(weights).unwrap();
        let mut x = gpu.floats(cols + 3).unwrap();
        let input: Vec<f32> = (0..cols)
            .map(|c| ((c * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        x.get_mut()[3..].copy_from_slice(&input);
        let mut y = gpu.floats(rows + 2).unwrap();
        y.get_mut().fill(f32::NAN);
        let mut batch = gpu.batch().unwrap();
        // Skip one row of weights, three inputs and two outputs.
        batch
            .matvec(format, &w, row_bytes, rows, cols, 0.5, (&x, 3), (&y, 2))
            .unwrap();
        batch.run().unwrap();
        let matrix = &weights[row_bytes..];
        for row in 0..rows {
            let want = 0.5 * quant::dot_row_f64(format, matrix, cols, row, &input);
            let mut size = 0.0f64;
            let mut decoded = vec![0.0f32; cols];
            quant::dequantize_row(format, matrix, cols, row, &mut decoded);
            for (w, x) in decoded.iter().zip(&input) {
                size += f64::from((w * x).abs());
            }
            let got = f64::from(y.get()[2 + row]);
            assert!(
                (got - want).abs() <= 1e-5 * size.max(1e-30),
                "{}, row {row}: got {got}, want {want}",
                format.name()
            );
        }
        assert!(
            y.get()[0].is_nan() && y.get()[1].is_nan(),
            "wrote before its output"
        );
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

    #[test]
    fn the_feed_forward_steps_match_plain_arithmetic() {
        let gpu = Gpu::new().expect("this Mac has a Metal device");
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
}
