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
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize,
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
    /// Whether the source has a `decode16`, which the kernel for batches
    /// (`mm.metal`) is built on.
    tiled: bool,
    /// Rows each SIMD group takes (`MATVEC_SPAN` in its source, for
    /// `MATVEC_JOB_SPAN`): more than one where a row is too little work
    /// for one SIMD group.
    span: usize,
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
            tiled: false,
            span: 1,
        }
    }

    const fn span(self, span: usize) -> Matvec {
        Matvec { span, ..self }
    }

    const fn prelude(self, prelude: &'static str) -> Matvec {
        Matvec { prelude, ..self }
    }

    const fn align(self, align: usize) -> Matvec {
        Matvec { align, ..self }
    }

    const fn tiled(self) -> Matvec {
        Matvec {
            tiled: true,
            ..self
        }
    }
}

/// The matvec kernel for each weight format that has one.
#[rustfmt::skip]
const MATVEC: &[Matvec] = &[
    Matvec::new(Format::Q8_0, include_str!("../kernels/gpu/q8_0.metal"), "matvec_q8_0").tiled(),
    Matvec::new(Format::F16, include_str!("../kernels/gpu/f16.metal"), "matvec_f16").align(2).tiled(),
    Matvec::new(Format::F32, include_str!("../kernels/gpu/f32.metal"), "matvec_f32").align(4).tiled(),
    Matvec::new(Format::Bf16, include_str!("../kernels/gpu/bf16.metal"), "matvec_bf16").align(2).tiled(),
    // MATVEC-KERNELS: one line per format, added with its shader.
    Matvec::new(Format::Q2_0, include_str!("../kernels/gpu/q2_0.metal"), "matvec_q2_0").align(2).span(4).tiled(),
    Matvec::new(Format::Nvfp4, include_str!("../kernels/gpu/nvfp4.metal"), "matvec_nvfp4").prelude(FP4).align(4).span(4).tiled(),
    Matvec::new(Format::Mxfp4, include_str!("../kernels/gpu/mxfp4.metal"), "matvec_mxfp4").prelude(FP4).span(4).tiled(),
    Matvec::new(Format::Iq1S, include_str!("../kernels/gpu/iq1_s.metal"), "matvec_iq1_s").prelude(include_str!("../kernels/gpu/iq1_s_grid.metal")).align(2).span(4).tiled(),
    Matvec::new(Format::Iq2Xxs, include_str!("../kernels/gpu/iq2_xxs.metal"), "matvec_iq2_xxs").prelude(include_str!("../kernels/gpu/iq2_xxs_grid.metal")).align(2).span(4).tiled(),
    Matvec::new(Format::Iq2Xs, include_str!("../kernels/gpu/iq2_xs.metal"), "matvec_iq2_xs").prelude(include_str!("../kernels/gpu/iq2_xs_grid.metal")).align(2).span(4).tiled(),
    Matvec::new(Format::Iq2S, include_str!("../kernels/gpu/iq2_s.metal"), "matvec_iq2_s").prelude(include_str!("../kernels/gpu/iq2_s_grid.metal")).align(2).span(4).tiled(),
    Matvec::new(Format::Q4K, include_str!("../kernels/gpu/q4_k.metal"), "matvec_q4_k").align(4).tiled(),
    Matvec::new(Format::Q5K, include_str!("../kernels/gpu/q5_k.metal"), "matvec_q5_k").align(4).tiled(),
    Matvec::new(Format::Q6K, include_str!("../kernels/gpu/q6_k.metal"), "matvec_q6_k").align(2).tiled(),
    Matvec::new(Format::Iq3Xxs, include_str!("../kernels/gpu/iq3_xxs.metal"), "matvec_iq3_xxs").prelude(include_str!("../kernels/gpu/iq3_xxs_grid.metal")).align(2).tiled(),
];

/// The kernel for batches, compiled after a format's own source.
const MATMAT: &str = include_str!("../kernels/gpu/mm.metal");

/// Inputs to a tile of `mm.metal`, and so to a job of a tiled product.
pub const TILE_PAIRS: usize = 32;
const TILE_ROWS: usize = 64;
const TILE_THREADS: usize = 128;

/// A whole number from -2047 to 2047 as the bits of an IEEE half, which
/// holds it exactly.
fn half_bits(value: i32) -> u32 {
    let n = value.unsigned_abs();
    if n == 0 {
        return 0;
    }
    let exponent = 31 - n.leading_zeros();
    let sign = if value < 0 { 0x8000 } else { 0 };
    sign | (exponent + 15) << 10 | (n << (10 - exponent)) & 0x3ff
}

/// The grid a codebook format's matvec decodes with, as halves: the name
/// it has in the kernel's source (`<grid>_h`) and its entries, each of
/// eight values, value j in half j, two halves to a word, low first. The
/// values are small whole numbers, which a half holds exactly, and a half
/// becomes a float on the device for next to nothing, where pulling a
/// byte out of a word and converting it costs several instructions a
/// weight.
fn half_grid(format: Format) -> Option<(&'static str, Vec<[u32; 4]>)> {
    use crate::quant::tables;
    let entries = |grid: &[u64], signed: bool| -> Vec<[u32; 4]> {
        let value = |entry: u64, j: usize| {
            let byte = (entry >> (8 * j)) as u8;
            half_bits(if signed {
                i32::from(byte as i8)
            } else {
                i32::from(byte)
            })
        };
        grid.iter()
            .map(|&entry| {
                std::array::from_fn(|j| value(entry, 2 * j) | value(entry, 2 * j + 1) << 16)
            })
            .collect()
    };
    Some(match format {
        Format::Iq2Xxs => ("iq2xxs_grid_h", entries(&tables::IQ2XXS_GRID, false)),
        Format::Iq2Xs => ("iq2xs_grid_h", entries(&tables::IQ2XS_GRID, false)),
        Format::Iq2S => ("iq2s_grid_h", entries(&tables::IQ2S_GRID, false)),
        Format::Iq1S => ("iq1s_grid_h", entries(&tables::IQ1S_GRID, true)),
        _ => return None,
    })
}

/// [`half_grid`] as Metal source, `constant uint4 name[] = { ... };`, or
/// nothing for a format without one.
fn half_tables(format: Format) -> String {
    let Some((name, entries)) = half_grid(format) else {
        return String::new();
    };
    let mut out = format!("constant uint4 {name}[{}] = {{\n", entries.len());
    for [a, b, c, d] in entries {
        out += &format!("    {{0x{a:08x}, 0x{b:08x}, 0x{c:08x}, 0x{d:08x}}},\n");
    }
    out + "};\n"
}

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
    jobs: u32,
    batch: u32,
    used: u32,
    x_step: u32,
    y_step: u32,
    row_bytes: u32,
}

/// The kernels of `graph.metal`, by name.
const GRAPH: &[&str] = &[
    "norm_rows",
    "head_norms",
    "norm_wide",
    "norm_wides",
    "depth_mix",
    "depth_mix_plus",
    "control_down",
    "control_downs",
    "control",
    "controls",
    "conv",
    "conv_pair",
    "conv_keep",
    "store_kv",
    "attend_scores",
    "attend_weights",
    "attend_softmax",
    "attend_values",
    "attend_gate",
    "softcap",
    "topk",
    "bucket",
    "situ_at",
    "weighted_sum_at",
    "weighted_sum_conv",
];

/// The kernels of `vit.metal`, the vision encoder's steps, by name. They
/// run through [`Batch::graph`] as the kernels of `graph.metal` do.
const VIT: &[&str] = &[
    "vit_norm",
    "vit_bias",
    "vit_add",
    "vit_rope",
    "vit_softmax",
    "vit_merge",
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

/// How one dispatch of products is laid out: see `common.metal`.
pub struct Shape<'a> {
    /// Positions in the batch.
    pub batch: usize,
    /// Floats from one position's input, and output, to the next's.
    pub x_step: usize,
    pub y_step: usize,
    /// A tile at a time, with the kernel for batches: much faster for
    /// many positions, and not the matvec kernels' last bits. The format
    /// must be one [`Gpu::tiles`] has.
    pub tiled: bool,
    /// Bytes from one row of the weights to the next, when that is more
    /// than a row's own bytes: a matrix that lies inside a wider one. 0
    /// for rows one after another. Tiled products only.
    pub row_stride: usize,
    /// For a plain matrix: how many inputs each position has, and the
    /// floats from one of them to the next. Each gives `rows` outputs,
    /// one's after the other's. (1, 0) for one input a position.
    pub fan: (usize, usize),
    /// The experts each position chose, when the weights are experts.
    pub chosen: Option<Chosen<'a>>,
}

/// A batch's expert work, as the `bucket` kernel grouped it.
pub struct Chosen<'a> {
    /// Experts each position chose.
    pub used: usize,
    /// Floats from one slot's input to the next: 0 when they share it.
    pub x_stride: usize,
    /// Bytes of one expert's matrix.
    pub expert_bytes: usize,
    /// How many experts the weights hold.
    pub experts: usize,
    /// The job table, as uints: a buffer, an offset in floats, and the
    /// most jobs it can have. A tiled product's jobs have at most
    /// [`TILE_PAIRS`] entries.
    pub table: (&'a Floats, usize, usize),
    /// One factor per expert.
    pub scales: (&'a Floats, usize),
}

impl Shape<'_> {
    /// One product, with one input and one output.
    pub const ONE: Shape<'static> = Shape {
        batch: 1,
        x_step: 0,
        y_step: 0,
        tiled: false,
        row_stride: 0,
        fan: (1, 0),
        chosen: None,
    };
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
    /// Each format's pipeline, the alignment its weights need and the
    /// rows each of its SIMD groups takes.
    matvec: HashMap<Format, (Pipeline, usize, usize)>,
    /// The kernel for batches, for each format it is built for.
    matmat: HashMap<Format, Pipeline>,
    /// The same in half precision, when the device was opened with it.
    matmat_half: HashMap<Format, Pipeline>,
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
    ///
    /// With `LLISP_HALF` set, the kernel for batches is also built in half
    /// precision, for a [`Batch`] that asks for it.
    pub fn new() -> Result<Gpu> {
        Gpu::open(std::env::var_os("LLISP_HALF").is_some())
    }

    /// The same, saying whether to build the half-precision kernels.
    pub fn open(half: bool) -> Result<Gpu> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| failed("open", "this machine has no Metal device"))?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| failed("open", "no command queue"))?;
            let mut matvec = HashMap::new();
            let mut matmat = HashMap::new();
            let mut matmat_half = HashMap::new();
            for kernel in MATVEC {
                let source = format!(
                    "#define MATVEC_SPAN {}\n{}\n{}\n{}",
                    kernel.span,
                    kernel.prelude,
                    half_tables(kernel.format),
                    kernel.source
                );
                let pipeline = compile(&device, &source, kernel.name)?;
                if pipeline.threadExecutionWidth() != LANES {
                    return Err(failed(
                        kernel.name,
                        "this device's SIMD groups are not 32 wide",
                    ));
                }
                matvec.insert(kernel.format, (pipeline, kernel.align, kernel.span));
                if kernel.tiled {
                    let source = format!("{source}\n{MATMAT}");
                    matmat.insert(kernel.format, compile(&device, &source, "matmat")?);
                    if half {
                        let source = format!("#define TILE_HALF 1\n{source}");
                        let pipeline = compile(&device, &source, "matmat")?;
                        matmat_half.insert(kernel.format, pipeline);
                    }
                }
            }
            let mut other = HashMap::new();
            for &(source, function) in OTHER {
                other.insert(function, compile(&device, source, function)?);
            }
            let graph = include_str!("../kernels/gpu/graph.metal");
            for &function in GRAPH {
                other.insert(function, compile(&device, graph, function)?);
            }
            let vit = include_str!("../kernels/gpu/vit.metal");
            for &function in VIT {
                other.insert(function, compile(&device, vit, function)?);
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
                matmat,
                matmat_half,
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

    /// Whether a batch's products with weights in this format can go a
    /// tile at a time.
    pub fn tiles(&self, format: Format) -> bool {
        self.matmat.contains_key(&format)
    }

    /// Whether the half-precision kernels were built.
    pub fn has_half(&self) -> bool {
        !self.matmat_half.is_empty()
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
        let encoder = new_encoder(&command).ok_or_else(|| failed("batch", "no encoder"))?;
        Ok(Batch {
            gpu: self,
            command,
            encoder,
            half: false,
            started: std::time::Instant::now(),
            uses: Vec::new(),
            opaque: false,
        })
    }
}

/// Kernel runs being collected into one command buffer.
pub struct Batch<'g> {
    gpu: &'g Gpu,
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    half: bool,
    /// When collecting began, for the profile.
    started: std::time::Instant,
    /// What the kernel runs since the last barrier used, when it is known.
    uses: Vec<Use>,
    /// Whether one of them was a kernel that could use anything.
    opaque: bool,
}

impl Batch<'_> {
    /// Whether this batch's tiled products are multiplied in half
    /// precision from here on: see `mm.metal`. Only on a device opened
    /// with those kernels.
    pub fn half(&mut self, on: bool) {
        self.half = on && self.gpu.has_half();
    }

    /// See [`Gpu::tiles`].
    pub fn tiles(&self, format: Format) -> bool {
        self.gpu.tiles(format)
    }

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
        self.products(format, (weights, at), rows, cols, scale, x, y, &Shape::ONE)
    }

    /// The same product for a batch of positions, in one dispatch: `x`
    /// and `y` are the first position's, and `shape` says where the
    /// others' are and, for expert weights, which experts each chose.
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
        shape: &Shape,
    ) -> Result<()> {
        let what = format.name();
        let (matrix, at) = weights;
        let gpu = self.gpu;
        let Some((pipeline, align, span)) = gpu.matvec.get(&format) else {
            return Err(EngineError::NotImplemented(
                "a Metal kernel for this weight format",
            ));
        };
        if !cols.is_multiple_of(format.block_values()) {
            return Err(failed(what, format!("{cols} columns is not whole blocks")));
        }
        let batch = shape.batch;
        let (used, x_stride, expert_bytes, experts, jobs) = match &shape.chosen {
            Some(c) => (
                c.used,
                c.x_stride,
                c.expert_bytes,
                c.experts.max(1),
                c.table.2,
            ),
            None => {
                let (used, x_stride) = shape.fan;
                let jobs = if shape.tiled {
                    (batch * used).div_ceil(TILE_PAIRS)
                } else {
                    1
                };
                (used, x_stride, 0, 1, jobs)
            }
        };
        if shape.row_stride != 0 && !shape.tiled {
            return Err(failed(what, "rows apart need the kernel for batches"));
        }
        let row_bytes = match shape.row_stride {
            0 => format.row_bytes(cols),
            stride => stride,
        };
        let built = if self.half {
            &gpu.matmat_half
        } else {
            &gpu.matmat
        };
        let tiles = match built.get(&format) {
            Some(tiles) if shape.tiled => Some(tiles),
            None if shape.tiled => {
                return Err(EngineError::NotImplemented(
                    "a Metal kernel for batches in this weight format",
                ));
            }
            _ => None,
        };
        if rows == 0 || batch == 0 || used == 0 || jobs == 0 {
            return Ok(());
        }
        // With experts, every one of them must lie inside the weights;
        // which ones are read is only known on the device.
        let need = (rows - 1) * row_bytes + format.row_bytes(cols);
        let last_x = x.1 + (batch - 1) * shape.x_step + (used - 1) * x_stride + cols;
        let last_y = y.1 + (batch - 1) * shape.y_step + used * rows;
        let table_fits = shape.chosen.as_ref().is_none_or(|c| {
            c.table.1 + 1 + 3 * jobs + batch * used <= c.table.0.len
                && c.scales.1 + experts <= c.scales.0.len
        });
        if at + need.max(experts * expert_bytes) > matrix.bytes()
            || last_x > x.0.len
            || last_y > y.0.len
            || !table_fits
        {
            return Err(failed(what, "a buffer is too short for this product"));
        }
        if !(matrix.skip() + at).is_multiple_of(*align) {
            return Err(failed(
                what,
                format!("weights must start on a multiple of {align} bytes"),
            ));
        }
        let params = MatvecParams {
            rows: rows as u32,
            cols: cols as u32,
            scale,
            x_stride: x_stride as u32,
            expert_bytes: expert_bytes as u32,
            jobs: shape.chosen.as_ref().map_or(u32::MAX, |c| c.table.1 as u32),
            // Without a job table the kernels count inputs, not positions.
            batch: (batch * if shape.chosen.is_some() { 1 } else { used }) as u32,
            used: used as u32,
            x_step: shape.x_step as u32,
            y_step: shape.y_step as u32,
            row_bytes: row_bytes as u32,
        };
        let (ids, scales) = match &shape.chosen {
            Some(c) => (c.table.0, c.scales),
            None => (&gpu.zero, (&gpu.one, 0)),
        };
        let whole = |b: &ProtocolObject<dyn MTLBuffer>| (address(b), 0, usize::MAX);
        let f32s = size_of::<f32>();
        self.reads_writes(
            &[
                (address(&x.0.raw), x.1 * f32s, last_x * f32s),
                whole(matrix.raw()),
                whole(&ids.raw),
                whole(&scales.0.raw),
            ],
            &[(address(&y.0.raw), y.1 * f32s, last_y * f32s)],
        );
        self.encoder
            .setComputePipelineState(tiles.unwrap_or(pipeline));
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
            self.encoder.setBuffer_offset_atIndex(Some(&ids.raw), 0, 4);
            self.encoder.setBuffer_offset_atIndex(
                Some(&scales.0.raw),
                scales.1 * size_of::<f32>(),
                5,
            );
        }
        let (grid, threads) = match tiles {
            Some(_) => ((rows.div_ceil(TILE_ROWS), jobs), TILE_THREADS),
            None => ((rows.div_ceil(*span) * jobs, 1), LANES),
        };
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: grid.0,
                height: grid.1,
                depth: 1,
            },
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
        if profile().is_some() {
            self.profiled(&format!("{what} {rows}x{cols}"));
        }
        Ok(())
    }

    /// Runs one kernel of `graph.metal`. `m` and `c` are its working
    /// memory and constants, `extra` its buffers 2 and 3, and `params`
    /// its parameter struct as 32-bit words. It runs for each of
    /// `spread.0` positions, whose working memories are `spread.1` floats
    /// apart. The kernels trust their parameters: the caller answers for
    /// every offset in them.
    #[allow(clippy::too_many_arguments)]
    pub fn graph(
        &mut self,
        kernel: &'static str,
        m: &Floats,
        c: &Floats,
        extra: [Option<&Floats>; 2],
        params: &[u32],
        grid: Grid,
        spread: (usize, usize),
    ) {
        self.anything();
        let pipeline = &self.gpu.other[kernel];
        let (depth, step) = (spread.0, spread.1 as u32);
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
            self.encoder.setBytes_length_atIndex(
                NonNull::from(&step).cast::<c_void>(),
                size_of::<u32>(),
                5,
            );
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let deep = |width| MTLSize {
            width,
            height: 1,
            depth,
        };
        match grid {
            // `control_down` takes DOWN_THREADS to a row, and so does
            // `control_downs`.
            Grid::Groups(groups) if kernel.starts_with("control_down") => self
                .encoder
                .dispatchThreadgroups_threadsPerThreadgroup(deep(groups), size(8 * LANES)),
            Grid::Groups(groups) => self
                .encoder
                .dispatchThreadgroups_threadsPerThreadgroup(deep(groups), size(LANES)),
            // `depth_mix` takes as many threads as it can, a multiple of
            // 256 up to MIX_THREADS, and so does `depth_mix_plus`.
            Grid::Wide { groups, .. } if kernel.starts_with("depth_mix") => {
                let most = pipeline.maxTotalThreadsPerThreadgroup().min(1024) / 256 * 256;
                self.encoder
                    .dispatchThreadgroups_threadsPerThreadgroup(deep(groups), size(most.max(256)))
            }
            Grid::Wide { groups, threads } => self
                .encoder
                .dispatchThreadgroups_threadsPerThreadgroup(deep(groups), size(threads)),
            Grid::Plane { width, height } => {
                let lanes = pipeline.threadExecutionWidth();
                self.encoder.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: width.div_ceil(lanes) * lanes,
                        height,
                        depth,
                    },
                    size(lanes),
                );
            }
            Grid::Threads(threads) => {
                // `control` and `controls` take CONTROL_SPLIT threads to a
                // value.
                let threads = if kernel == "control" || kernel == "controls" {
                    4 * threads
                } else {
                    threads
                };
                let width = pipeline.threadExecutionWidth();
                self.encoder.dispatchThreads_threadsPerThreadgroup(
                    deep(threads.div_ceil(width) * width),
                    size(width),
                );
            }
        }
        self.profiled(kernel);
    }

    fn flat(
        &mut self,
        kernel: &'static str,
        buffers: &[&Floats],
        params: (NonNull<c_void>, usize),
        threads: usize,
    ) {
        self.anything();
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
        self.profiled(kernel);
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

    /// With a profile on: runs what was collected so far, which is the
    /// one kernel just encoded, keeps the device's time for it under
    /// `what`, and starts a new command buffer.
    fn profiled(&mut self, what: &str) {
        let Some(profile) = profile() else { return };
        if whole() {
            return;
        }
        self.encoder.endEncoding();
        self.command.commit();
        self.command.waitUntilCompleted();
        note(profile, what, device_seconds(&self.command));
        let command = self.gpu.queue.commandBuffer().expect("a command buffer");
        let encoder = new_encoder(&command).expect("an encoder");
        self.command = command;
        self.encoder = encoder;
        self.uses.clear();
        self.opaque = false;
    }

    /// Runs everything collected, in order, and waits for it.
    pub fn run(self) -> Result<()> {
        self.encoder.endEncoding();
        let collected = self.started.elapsed().as_secs_f64();
        let committed = std::time::Instant::now();
        self.command.commit();
        self.command.waitUntilCompleted();
        if let (Some(profile), true) = (profile(), whole()) {
            note(profile, "(collecting)", collected);
            note(profile, "(waiting)", committed.elapsed().as_secs_f64());
            note(profile, "(on the device)", device_seconds(&self.command));
        }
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

/// A compute encoder whose kernel runs may overlap: the batch puts a
/// barrier between two runs only where the second could see what the
/// first does (see `Batch::reads_writes`).
fn new_encoder(
    command: &ProtocolObject<dyn MTLCommandBuffer>,
) -> Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>> {
    command.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
}

/// Bytes `start..end` of the buffer at `buffer`, read or written by a
/// kernel run since the last barrier.
struct Use {
    buffer: usize,
    start: usize,
    end: usize,
    written: bool,
}

fn address(buffer: &ProtocolObject<dyn MTLBuffer>) -> usize {
    (buffer as *const ProtocolObject<dyn MTLBuffer>).cast::<()>() as usize
}

impl Batch<'_> {
    fn barrier(&mut self) {
        self.encoder
            .memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.uses.clear();
        self.opaque = false;
    }

    /// Before a product, which reads `reads` and writes `writes` (buffer,
    /// first byte, end): a barrier if a run since the last one wrote
    /// what it reads or used what it writes, so that products of one input
    /// into different outputs, as a layer's projections are, run side by
    /// side.
    fn reads_writes(&mut self, reads: &[(usize, usize, usize)], writes: &[(usize, usize, usize)]) {
        let meets = |(buffer, start, end): (usize, usize, usize), u: &Use| {
            buffer == u.buffer && start < u.end && u.start < end
        };
        let conflict = self.opaque
            || self.uses.iter().any(|u| {
                writes.iter().any(|&w| meets(w, u))
                    || (u.written && reads.iter().any(|&r| meets(r, u)))
            });
        if conflict {
            self.barrier();
        }
        let uses = reads
            .iter()
            .map(|&r| (r, false))
            .chain(writes.iter().map(|&w| (w, true)));
        for ((buffer, start, end), written) in uses {
            self.uses.push(Use {
                buffer,
                start,
                end,
                written,
            });
        }
    }

    /// Before any other kernel, whose reads and writes the batch does not
    /// know: a barrier on each side of it.
    fn anything(&mut self) {
        if self.opaque || !self.uses.is_empty() {
            self.barrier();
        }
        self.opaque = true;
    }
}

type Profile = std::sync::Mutex<std::collections::BTreeMap<String, (usize, f64)>>;

/// The device's time for a completed command buffer, in seconds.
fn device_seconds(command: &ProtocolObject<dyn MTLCommandBuffer>) -> f64 {
    // SAFETY: two properties of a completed command buffer, each a double
    // of seconds.
    unsafe {
        let end: f64 = objc2::msg_send![command, GPUEndTime];
        let start: f64 = objc2::msg_send![command, GPUStartTime];
        end - start
    }
}

fn note(profile: &Profile, what: &str, seconds: f64) {
    let mut times = profile.lock().unwrap();
    let entry = times.entry(what.to_string()).or_insert((0, 0.0));
    entry.0 += 1;
    entry.1 += seconds;
}

/// `LLISP_PROFILE=whole` leaves a batch one command buffer and keeps
/// three times for it instead: collecting its kernel runs, waiting for it
/// once committed, and what of the wait the device spent running it.
fn whole() -> bool {
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WHOLE.get_or_init(|| std::env::var_os("LLISP_PROFILE").is_some_and(|v| v == "whole"))
}

/// With `LLISP_PROFILE` set, every kernel runs in a command buffer of its
/// own and the device's time for it is kept by kernel: slower in all, and
/// it says where a batch's time goes. A lone kernel takes longer than it
/// adds to a batch, the small ones several times longer.
fn profile() -> Option<&'static Profile> {
    static PROFILE: std::sync::OnceLock<Option<Profile>> = std::sync::OnceLock::new();
    PROFILE
        .get_or_init(|| std::env::var_os("LLISP_PROFILE").map(|_| Profile::default()))
        .as_ref()
}

/// Prints what the profile gathered, the largest first, and forgets it.
pub fn print_profile() {
    let Some(profile) = profile() else { return };
    let mut rows: Vec<_> = std::mem::take(&mut *profile.lock().unwrap())
        .into_iter()
        .collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let all: f64 = rows.iter().map(|row| row.1.1).sum();
    eprintln!(
        "profile: {:.1} ms on the device in {} kernels",
        all * 1e3,
        rows.iter().map(|row| row.1.0).sum::<usize>()
    );
    for (what, (count, time)) in rows {
        eprintln!(
            "  {what:20} {count:7} runs {:9.2} ms {:5.1}%  {:7.1} us each",
            time * 1e3,
            100.0 * time / all,
            time * 1e6 / count as f64
        );
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;
