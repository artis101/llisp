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
    /// Whether the source has a `decode16`, which the kernel for batches
    /// (`mm.metal`) is built on.
    tiled: bool,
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
        }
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
    // MATVEC-KERNELS: one line per format, added with its shader.
    Matvec::new(Format::Q2_0, include_str!("../kernels/gpu/q2_0.metal"), "matvec_q2_0").align(2).tiled(),
    Matvec::new(Format::Nvfp4, include_str!("../kernels/gpu/nvfp4.metal"), "matvec_nvfp4").prelude(FP4).align(4).tiled(),
    Matvec::new(Format::Mxfp4, include_str!("../kernels/gpu/mxfp4.metal"), "matvec_mxfp4").prelude(FP4).tiled(),
    Matvec::new(Format::Iq1S, include_str!("../kernels/gpu/iq1_s.metal"), "matvec_iq1_s").prelude(include_str!("../kernels/gpu/iq1_s_grid.metal")).align(2).tiled(),
    Matvec::new(Format::Iq2Xxs, include_str!("../kernels/gpu/iq2_xxs.metal"), "matvec_iq2_xxs").prelude(include_str!("../kernels/gpu/iq2_xxs_grid.metal")).align(2).tiled(),
    Matvec::new(Format::Iq2Xs, include_str!("../kernels/gpu/iq2_xs.metal"), "matvec_iq2_xs").prelude(include_str!("../kernels/gpu/iq2_xs_grid.metal")).align(2).tiled(),
    Matvec::new(Format::Iq2S, include_str!("../kernels/gpu/iq2_s.metal"), "matvec_iq2_s").prelude(include_str!("../kernels/gpu/iq2_s_grid.metal")).align(2).tiled(),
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
    "norm_wide",
    "depth_mix",
    "control",
    "conv",
    "conv_keep",
    "store_kv",
    "attend_scores",
    "attend_weights",
    "attend_values",
    "attend_gate",
    "softcap",
    "topk",
    "bucket",
    "situ_at",
    "weighted_sum_at",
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
    /// Each format's pipeline and the alignment its weights need.
    matvec: HashMap<Format, (Pipeline, usize)>,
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
                let source = format!("{}\n{}", kernel.prelude, kernel.source);
                let pipeline = compile(&device, &source, kernel.name)?;
                if pipeline.threadExecutionWidth() != LANES {
                    return Err(failed(
                        kernel.name,
                        "this device's SIMD groups are not 32 wide",
                    ));
                }
                matvec.insert(kernel.format, (pipeline, kernel.align));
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
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| failed("batch", "no encoder"))?;
        Ok(Batch {
            gpu: self,
            command,
            encoder,
            half: false,
        })
    }
}

/// Kernel runs being collected into one command buffer.
pub struct Batch<'g> {
    gpu: &'g Gpu,
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    half: bool,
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
        let Some((pipeline, align)) = gpu.matvec.get(&format) else {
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
            None => ((rows * jobs, 1), LANES),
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
            Grid::Groups(groups) => self
                .encoder
                .dispatchThreadgroups_threadsPerThreadgroup(deep(groups), size(LANES)),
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
                let width = pipeline.threadExecutionWidth();
                self.encoder.dispatchThreads_threadsPerThreadgroup(
                    deep(threads.div_ceil(width) * width),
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

    /// Valid weights for `rows` rows of `cols` in any format with a
    /// kernel, as bytes.
    fn any_weights(format: Format, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        match format {
            Format::F32 => noise(rows * cols, seed)
                .iter()
                .flat_map(|&b| ((f32::from(b) - 127.5) / 96.0).to_le_bytes())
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
        let gpu = Gpu::new().expect("this Mac has a Metal device");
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
        let gpu = Gpu::new().expect("this Mac has a Metal device");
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
            let rms = (single.iter().map(|&v| f64::from(v * v)).sum::<f64>() / single.len() as f64)
                .sqrt();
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
