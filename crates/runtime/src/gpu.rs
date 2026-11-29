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

unsafe extern "C" {
    fn mlock(addr: *const c_void, len: usize) -> i32;
}

/// Threads in one SIMD group, which every matvec kernel is written for.
const LANES: usize = 32;

/// What every kernel's source starts with.
const COMMON: &str = include_str!("../kernels/gpu/common.metal");

/// How one format's matvec kernel is built.
struct Matvec {
    format: Format,
    /// Source compiled between `common.metal` and the kernel's own: the
    /// lookup tables it reads, or nothing.
    prelude: &'static str,
    source: &'static str,
    name: &'static str,
    /// What the first weight's address must be a multiple of: the widest
    /// word the kernel reads from the weights.
    align: usize,
}

impl Matvec {
    /// A kernel with no prelude that reads the weights byte by byte.
    const fn new(format: Format, source: &'static str, name: &'static str) -> Matvec {
        Matvec {
            format,
            prelude: "",
            source,
            name,
            align: 1,
        }
    }

    const fn prelude(self, prelude: &'static str) -> Matvec {
        Matvec { prelude, ..self }
    }

    const fn align(self, align: usize) -> Matvec {
        Matvec { align, ..self }
    }
}

/// The matvec kernel for each weight format that has one.
#[rustfmt::skip]
const MATVEC: &[Matvec] = &[
    Matvec::new(Format::Q8_0, include_str!("../kernels/gpu/q8_0.metal"), "matvec_q8_0"),
    Matvec::new(Format::F16, include_str!("../kernels/gpu/f16.metal"), "matvec_f16").align(2),
    Matvec::new(Format::F32, include_str!("../kernels/gpu/f32.metal"), "matvec_f32").align(4),
    // MATVEC-KERNELS: one line per format, added with its shader.
    Matvec::new(Format::Q2_0, include_str!("../kernels/gpu/q2_0.metal"), "matvec_q2_0").align(2),
    Matvec::new(Format::Nvfp4, include_str!("../kernels/gpu/nvfp4.metal"), "matvec_nvfp4").prelude(FP4).align(4),
    Matvec::new(Format::Mxfp4, include_str!("../kernels/gpu/mxfp4.metal"), "matvec_mxfp4").prelude(FP4),
    Matvec::new(Format::Iq1S, include_str!("../kernels/gpu/iq1_s.metal"), "matvec_iq1_s").prelude(include_str!("../kernels/gpu/iq1_s_grid.metal")).align(2),
    Matvec::new(Format::Iq2Xxs, include_str!("../kernels/gpu/iq2_xxs.metal"), "matvec_iq2_xxs").prelude(include_str!("../kernels/gpu/iq2_xxs_grid.metal")).align(2),
    Matvec::new(Format::Iq2Xs, include_str!("../kernels/gpu/iq2_xs.metal"), "matvec_iq2_xs").prelude(include_str!("../kernels/gpu/iq2_xs_grid.metal")).align(2),
    Matvec::new(Format::Iq2S, include_str!("../kernels/gpu/iq2_s.metal"), "matvec_iq2_s").prelude(include_str!("../kernels/gpu/iq2_s_grid.metal")).align(2),
    Matvec::new(Format::Q4K, include_str!("../kernels/gpu/q4_k.metal"), "matvec_q4_k").align(4),
    Matvec::new(Format::Q5K, include_str!("../kernels/gpu/q5_k.metal"), "matvec_q5_k").align(4),
    Matvec::new(Format::Q6K, include_str!("../kernels/gpu/q6_k.metal"), "matvec_q6_k").align(2),
    Matvec::new(Format::Iq3Xxs, include_str!("../kernels/gpu/iq3_xxs.metal"), "matvec_iq3_xxs").prelude(include_str!("../kernels/gpu/iq3_xxs_grid.metal")).align(2),
];

/// The E2M1 decode MXFP4 and NVFP4 share.
const FP4: &str = include_str!("../kernels/gpu/fp4.metal");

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
    x_stride: u32,
    expert_bytes: u32,
    first_id: u32,
}

/// The kernels of `graph.metal`, by name.
const GRAPH: &[&str] = &[
    "norm_rows",
    "norm_wide",
    "depth_mix",
    "control",
    "conv",
    "store_kv",
    "attend_scores",
    "attend_weights",
    "attend_values",
    "topk",
    "situ_at",
    "weighted_sum_at",
];

/// How a graph kernel is spread over the device.
#[derive(Debug, Clone, Copy)]
pub enum Grid {
    /// At least this many threads, each on its own.
    Threads(usize),
    /// This many threadgroups of one 32-lane SIMD group.
    Groups(usize),
    /// At least this many threads in a plane, each on its own.
    Plane { width: usize, height: usize },
    /// This many threadgroups of several SIMD groups each, for a kernel
    /// that shares one long vector among all the threads of a group.
    Wide { groups: usize, threads: usize },
}

/// Memory a kernel can be given.
pub trait Bound {
    #[doc(hidden)]
    fn raw(&self) -> &ProtocolObject<dyn MTLBuffer>;
    /// Bytes before the first usable one.
    #[doc(hidden)]
    fn skip(&self) -> usize;
    /// Usable bytes.
    #[doc(hidden)]
    fn bytes(&self) -> usize;
}

impl Bound for Floats {
    fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    fn skip(&self) -> usize {
        0
    }

    fn bytes(&self) -> usize {
        self.len * size_of::<f32>()
    }
}

impl Bound for Weights {
    fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    fn skip(&self) -> usize {
        self.skip
    }

    fn bytes(&self) -> usize {
        self.len
    }
}

/// Several products of one shape in one dispatch: see `common.metal`.
pub struct Slots<'a> {
    pub count: usize,
    /// Floats from one slot's input to the next: 0 when they share it.
    pub x_stride: usize,
    /// Bytes of one expert's matrix.
    pub expert_bytes: usize,
    /// How many experts the weights hold.
    pub experts: usize,
    /// Where the slots' expert numbers are, as uints: a buffer and an
    /// offset in floats.
    pub ids: (&'a Floats, usize),
    /// One factor per expert.
    pub scales: (&'a Floats, usize),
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
    /// Each format's pipeline and the alignment its weights need.
    matvec: HashMap<Format, (Pipeline, usize)>,
    other: HashMap<&'static str, Pipeline>,
    /// What a plain matrix is given for `ids` and `scales`.
    zero: Floats,
    one: Floats,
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
            for kernel in MATVEC {
                let source = format!("{}\n{}", kernel.prelude, kernel.source);
                let pipeline = compile(&device, &source, kernel.name)?;
                if pipeline.threadExecutionWidth() != LANES {
                    return Err(failed(
                        kernel.name,
                        "this device's SIMD groups are not 32 wide",
                    ));
                }
                matvec.insert(kernel.format, (pipeline, kernel.align));
            }
            let mut other = HashMap::new();
            for &(source, function) in OTHER {
                other.insert(function, compile(&device, source, function)?);
            }
            let graph = include_str!("../kernels/gpu/graph.metal");
            for &function in GRAPH {
                other.insert(function, compile(&device, graph, function)?);
            }
            let floats = |value: f32| -> Result<Floats> {
                let raw = device
                    .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
                    .ok_or_else(|| failed("alloc", "4 bytes refused"))?;
                let mut floats = Floats { raw, len: 1 };
                floats.set(&[value]);
                Ok(floats)
            };
            let (zero, one) = (floats(0.0)?, floats(1.0)?);
            Ok(Gpu {
                device,
                queue,
                matvec,
                other,
                zero,
                one,
            })
        })
    }

    /// What a plain product is given for its expert numbers and scales.
    pub fn zero(&self) -> &Floats {
        &self.zero
    }

    pub fn one(&self) -> &Floats {
        &self.one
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
        // Pages the system may drop are slow for the device to read: keep
        // them. A refusal only costs speed.
        // SAFETY: a range inside the caller's live mapping.
        unsafe {
            mlock(base.add(from).cast(), to - from);
        }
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
        let gpu = self.gpu;
        let plain = Slots {
            count: 1,
            x_stride: 0,
            expert_bytes: 0,
            experts: 1,
            ids: (&gpu.zero, 0),
            scales: (&gpu.one, 0),
        };
        self.products(format, (weights, at), rows, cols, scale, x, y, &plain)
    }

    /// The same product for each of `slots.count` experts, in one
    /// dispatch: slot `s` multiplies by the expert `ids[s]` names, and
    /// its `rows` outputs follow the previous slot's.
    #[allow(clippy::too_many_arguments)]
    pub fn products(
        &mut self,
        format: Format,
        weights: (&dyn Bound, usize),
        rows: usize,
        cols: usize,
        scale: f32,
        x: (&Floats, usize),
        y: (&Floats, usize),
        slots: &Slots,
    ) -> Result<()> {
        let what = format.name();
        let (matrix, at) = weights;
        let Some((pipeline, align)) = self.gpu.matvec.get(&format) else {
            return Err(EngineError::NotImplemented(
                "a Metal kernel for this weight format",
            ));
        };
        if !cols.is_multiple_of(format.block_values()) {
            return Err(failed(what, format!("{cols} columns is not whole blocks")));
        }
        let count = slots.count;
        // With experts, every one of them must lie inside the weights;
        // which one a slot reads is only known on the device.
        let need = rows * format.row_bytes(cols);
        let experts = slots.experts.max(1);
        let last_x = x.1 + (count - 1) * slots.x_stride + cols;
        if at + need.max(experts * slots.expert_bytes) > matrix.bytes()
            || last_x > x.0.len
            || y.1 + count * rows > y.0.len
            || slots.ids.1 + count > slots.ids.0.len
            || slots.scales.1 + experts > slots.scales.0.len
        {
            return Err(failed(what, "a buffer is too short for this product"));
        }
        if !(matrix.skip() + at).is_multiple_of(*align) {
            return Err(failed(
                what,
                format!("weights must start on a multiple of {align} bytes"),
            ));
        }
        if rows == 0 || count == 0 {
            return Ok(());
        }
        let params = MatvecParams {
            rows: rows as u32,
            cols: cols as u32,
            scale,
            x_stride: slots.x_stride as u32,
            expert_bytes: slots.expert_bytes as u32,
            first_id: slots.ids.1 as u32,
        };
        self.encoder.setComputePipelineState(pipeline);
        // SAFETY: the buffers are alive until the batch has run (the
        // command buffer retains them) and were checked to be long enough;
        // the indices match the kernels; `setBytes` copies `params` now.
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(matrix.raw()), matrix.skip() + at, 0);
            self.encoder
                .setBuffer_offset_atIndex(Some(&x.0.raw), x.1 * size_of::<f32>(), 1);
            self.encoder
                .setBuffer_offset_atIndex(Some(&y.0.raw), y.1 * size_of::<f32>(), 2);
            self.encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast::<c_void>(),
                size_of::<MatvecParams>(),
                3,
            );
            self.encoder
                .setBuffer_offset_atIndex(Some(&slots.ids.0.raw), 0, 4);
            self.encoder.setBuffer_offset_atIndex(
                Some(&slots.scales.0.raw),
                slots.scales.1 * size_of::<f32>(),
                5,
            );
        }
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows * count,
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

    /// Runs one kernel of `graph.metal`. `m` and `c` are its working
    /// memory and constants, `extra` its buffers 2 and 3, and `params`
    /// its parameter struct as 32-bit words. The kernels trust their
    /// parameters: the caller answers for every offset in them.
    pub fn graph(
        &mut self,
        kernel: &'static str,
        m: &Floats,
        c: &Floats,
        extra: [Option<&Floats>; 2],
        params: &[u32],
        grid: Grid,
    ) {
        let pipeline = &self.gpu.other[kernel];
        self.encoder.setComputePipelineState(pipeline);
        // SAFETY: as in `products`; offsets are the caller's to get right.
        unsafe {
            self.encoder.setBuffer_offset_atIndex(Some(&m.raw), 0, 0);
            self.encoder.setBuffer_offset_atIndex(Some(&c.raw), 0, 1);
            for (index, buffer) in extra.iter().enumerate() {
                if let Some(buffer) = buffer {
                    self.encoder
                        .setBuffer_offset_atIndex(Some(&buffer.raw), 0, 2 + index);
                }
            }
            self.encoder.setBytes_length_atIndex(
                NonNull::from(params).cast::<c_void>(),
                std::mem::size_of_val(params),
                4,
            );
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        match grid {
            Grid::Groups(groups) => self
                .encoder
                .dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(LANES)),
            Grid::Wide { groups, threads } => self
                .encoder
                .dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads)),
            Grid::Plane { width, height } => {
                let lanes = pipeline.threadExecutionWidth();
                self.encoder.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: width.div_ceil(lanes) * lanes,
                        height,
                        depth: 1,
                    },
                    size(lanes),
                );
            }
            Grid::Threads(threads) => {
                let width = pipeline.threadExecutionWidth();
                self.encoder.dispatchThreads_threadsPerThreadgroup(
                    size(threads.div_ceil(width) * width),
                    size(width),
                );
            }
        }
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
        let gpu = Gpu::new().expect("this Mac has a Metal device");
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
        let gpu = Gpu::new().expect("this Mac has a Metal device");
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
        let gpu = Gpu::new().expect("this Mac has a Metal device");
        // The output head's rows past the vocabulary are padding.
        const VOCAB: usize = 200_058;
        for format in MATRIX_FORMATS {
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

    #[test]
    fn every_expert_format_has_a_kernel() {
        let gpu = Gpu::new().expect("this Mac has a Metal device");
        for format in EXPERT_FORMATS {
            assert!(gpu.has(format), "{}", format.name());
        }
    }

    #[test]
    fn misaligned_weights_are_refused() {
        let gpu = Gpu::new().expect("this Mac has a Metal device");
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

    /// Each expert format on real weights from the model at LLISP_MODEL:
    /// two experts of the first tensor in that format.
    #[test]
    fn real_expert_weights_match_the_decoder() {
        let Some(path) = std::env::var_os("LLISP_MODEL") else {
            println!("skipped: set LLISP_MODEL to a model file to run");
            return;
        };
        let file = crate::gguf::Gguf::open(&path).unwrap();
        let gpu = Gpu::new().expect("this Mac has a Metal device");
        for format in EXPERT_FORMATS {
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
}
