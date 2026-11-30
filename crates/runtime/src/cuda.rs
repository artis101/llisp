//! The device the model's heavy arithmetic runs on, for NVIDIA devices:
//! the Jetson first.
//!
//! This is the CUDA side of `gpu.rs`, with the same types and the same
//! calls, so that everything built on the device layer runs on either. A
//! kernel run is a launch on the context's stream, in order, and a
//! [`Batch`] waits for its launches when it is run. The kernels are in
//! `kernels/cuda/`, compiled from source when the device opens; the PTX
//! is kept in the user's cache directory (`$XDG_CACHE_HOME/llisp/ptx`, or
//! `~/.cache/llisp/ptx`), so a later open loads it from there.
//!
//! Nothing is linked against: the CUDA driver and its runtime compiler are
//! opened when a device is asked for, and a machine without them has no
//! device and runs on the processor.
//!
//! Memory the kernels use is page-locked memory of the host, which on a
//! Jetson the device reads and writes in place. A mapped file is not such
//! memory, so weights are copied out of the model file once, when it is
//! loaded.
//!
//! Fast math is off, as it is for the Metal kernels.

use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char, c_int, c_uint, c_void},
    sync::Arc,
};

use llisp_engine::{EngineError, Result};

use crate::quant::Format;

/// Threads in one warp, which every matvec kernel is written for.
const LANES: usize = 32;
/// Warps to a block of a matvec kernel: `WARPS` in `common.cuh`.
const WARPS: usize = 4;

/// What every kernel's source starts with.
const COMMON: &str = include_str!("../kernels/cuda/common.cuh");

/// How one format's matvec kernel is built.
struct Matvec {
    format: Format,
    /// Source compiled between `common.cuh` and the kernel's own: the
    /// lookup tables it reads, or nothing.
    prelude: &'static str,
    source: &'static str,
    name: &'static str,
    /// What the first weight's address must be a multiple of: the widest
    /// word the kernel reads from the weights.
    align: usize,
    /// Whether the source has a `decode16`, which the kernel for batches
    /// (`mm.cu`) is built on.
    tiled: bool,
    /// Rows to a warp: `MATVEC_JOB_ROWS` in `common.cuh`, 1 for a kernel
    /// built on `MATVEC_JOB`. The source is compiled with its
    /// `<NAME>_ROWS` set to this.
    rows: usize,
    /// Rows to a warp by the size of the matrix, where that is not the
    /// same for all: (fewest rows of a matrix, rows to a warp), the
    /// smallest first. A warp that takes more rows reads each input once
    /// for more of them, but a matrix of few rows then has too few warps
    /// to fill the device.
    sizes: &'static [(usize, usize)],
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
            rows: 1,
            sizes: &[],
        }
    }

    const fn prelude(self, prelude: &'static str) -> Matvec {
        Matvec { prelude, ..self }
    }

    const fn align(self, align: usize) -> Matvec {
        Matvec { align, ..self }
    }

    const fn rows(self, rows: usize) -> Matvec {
        Matvec { rows, ..self }
    }

    const fn sizes(self, sizes: &'static [(usize, usize)]) -> Matvec {
        Matvec { sizes, ..self }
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
    Matvec::new(Format::Q8_0, include_str!("../kernels/cuda/q8_0.cu"), "matvec_q8_0").align(2).sizes(&[(0, 1), (1024, 4)]).tiled(),
    Matvec::new(Format::F16, include_str!("../kernels/cuda/f16.cu"), "matvec_f16").align(2).tiled(),
    Matvec::new(Format::F32, include_str!("../kernels/cuda/f32.cu"), "matvec_f32").align(4).tiled(),
    Matvec::new(Format::Bf16, include_str!("../kernels/cuda/bf16.cu"), "matvec_bf16").align(2).tiled(),
    // MATVEC-KERNELS: one line per format, added with its kernel.
    Matvec::new(Format::Q2_0, include_str!("../kernels/cuda/q2_0.cu"), "matvec_q2_0").align(2).rows(4).tiled(),
    Matvec::new(Format::Nvfp4, include_str!("../kernels/cuda/nvfp4.cu"), "matvec_nvfp4").prelude(concat!(include_str!("../kernels/cuda/fp4.cuh"), include_str!("../kernels/cuda/tables.cuh"))).align(4).rows(4).tiled(),
    Matvec::new(Format::Mxfp4, include_str!("../kernels/cuda/mxfp4.cu"), "matvec_mxfp4").prelude(FP4).rows(4).tiled(),
    Matvec::new(Format::Iq1S, include_str!("../kernels/cuda/iq1_s.cu"), "matvec_iq1_s").prelude(include_str!("../kernels/cuda/iq1_s_grid.cuh")).align(2).rows(4).tiled(),
    Matvec::new(Format::Iq2Xxs, include_str!("../kernels/cuda/iq2_xxs.cu"), "matvec_iq2_xxs").prelude(include_str!("../kernels/cuda/iq2_xxs_grid.cuh")).align(2).rows(4).tiled(),
    Matvec::new(Format::Iq2Xs, include_str!("../kernels/cuda/iq2_xs.cu"), "matvec_iq2_xs").prelude(include_str!("../kernels/cuda/iq2_xs_grid.cuh")).align(2).rows(4).tiled(),
    Matvec::new(Format::Iq2S, include_str!("../kernels/cuda/iq2_s.cu"), "matvec_iq2_s").prelude(include_str!("../kernels/cuda/iq2_s_grid.cuh")).align(2).rows(4).tiled(),
    Matvec::new(Format::Q4K, include_str!("../kernels/cuda/q4_k.cu"), "matvec_q4_k").align(8).sizes(&[(0, 2), (1024, 4), (65536, 8)]).tiled(),
    Matvec::new(Format::Q5K, include_str!("../kernels/cuda/q5_k.cu"), "matvec_q5_k").align(4).rows(4).tiled(),
    Matvec::new(Format::Q6K, include_str!("../kernels/cuda/q6_k.cu"), "matvec_q6_k").align(2).sizes(&[(0, 2), (1024, 4)]).tiled(),
    Matvec::new(Format::Iq3Xxs, include_str!("../kernels/cuda/iq3_xxs.cu"), "matvec_iq3_xxs").prelude(include_str!("../kernels/cuda/iq3_xxs_grid.cuh")).align(2).rows(4).tiled(),
];

/// A format's matvec kernel as built for one size of matrix.
#[derive(Clone, Copy)]
struct Built {
    /// The fewest rows of a matrix it is for.
    from: usize,
    /// Rows to a warp.
    rows: usize,
    /// For inputs anywhere.
    any: Kernel,
    /// For inputs on boundaries of four floats.
    aligned: Kernel,
}

/// The kernel for batches, compiled after a format's own source.
const MATMAT: &str = include_str!("../kernels/cuda/mm.cu");

/// The E2M1 decode MXFP4 and NVFP4 share.
const FP4: &str = include_str!("../kernels/cuda/fp4.cuh");

/// Inputs to a tile of `mm.cu`, and so to a job of a tiled product.
pub const TILE_PAIRS: usize = 32;
const TILE_ROWS: usize = 128;
const TILE_THREADS: usize = 256;

/// Threads to a block of a kernel that works one value a thread.
const FLAT: usize = 64;

/// Kernels that are not a matvec: source and name.
const OTHER: &[(&str, &str)] = &[
    (include_str!("../kernels/cuda/moe.cu"), "situ"),
    (include_str!("../kernels/cuda/moe.cu"), "weighted_sum"),
];

/// The kernels of `graph.cu`, by name.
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

/// The kernels of `vit.cu`, the vision encoder's steps, by name. They run
/// through [`Batch::graph`] as the kernels of `graph.cu` do.
const VIT: &[&str] = &[
    "vit_norm",
    "vit_bias",
    "vit_add",
    "vit_rope",
    "vit_softmax",
    "vit_merge",
];

/// The most blocks a grid has along its second dimension. A plane that is
/// taller is given this many rows of blocks, and its kernel goes on to the
/// rows `gridDim.y` further down.
const GRID_HEIGHT: usize = 65535;

/// Must match `MatvecParams` in `common.cuh`.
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

/// Must match `SituParams` in `moe.cu`.
#[repr(C)]
struct SituParams {
    experts: u32,
    n_ff: u32,
    beta: f32,
    linear: f32,
}

/// Must match `MixParams` in `moe.cu`.
#[repr(C)]
struct MixParams {
    experts: u32,
    width: u32,
}

/// How a graph kernel is spread over the device.
#[derive(Debug, Clone, Copy)]
pub enum Grid {
    /// At least this many threads, each on its own.
    Threads(usize),
    /// This many blocks of one warp.
    Groups(usize),
    /// At least this many threads in a plane, each on its own.
    Plane { width: usize, height: usize },
    /// This many blocks of several warps each, for a kernel that shares
    /// one long vector among all the threads of a block.
    Wide { groups: usize, threads: usize },
}

/// Memory a kernel can be given.
pub trait Bound {
    /// Where the device finds it.
    #[doc(hidden)]
    fn at(&self) -> u64;
    /// Usable bytes.
    #[doc(hidden)]
    fn bytes(&self) -> usize;
}

impl Bound for Floats {
    fn at(&self) -> u64 {
        self.memory.device
    }

    fn bytes(&self) -> usize {
        self.len * size_of::<f32>()
    }
}

impl Bound for Weights {
    fn at(&self) -> u64 {
        self.memory.device
    }

    fn bytes(&self) -> usize {
        self.len
    }
}

/// How one dispatch of products is laid out: see `common.cuh`.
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

fn failed(what: &str, why: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(format!("cuda: {what}: {why}"))
}

type Handle = *mut c_void;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> Handle;
    fn dlsym(library: Handle, name: *const c_char) -> Handle;
}

const RTLD_NOW: c_int = 2;

/// The calls this layer makes into the CUDA driver and its compiler.
struct Api {
    init: unsafe extern "C" fn(c_uint) -> c_int,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
    device_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
    ctx_create: unsafe extern "C" fn(*mut Handle, c_uint, c_int) -> c_int,
    ctx_set: unsafe extern "C" fn(Handle) -> c_int,
    ctx_destroy: unsafe extern "C" fn(Handle) -> c_int,
    ctx_sync: unsafe extern "C" fn() -> c_int,
    module_load: unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int,
    module_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int,
    host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    host_device: unsafe extern "C" fn(*mut u64, *mut c_void, c_uint) -> c_int,
    host_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    #[allow(clippy::type_complexity)]
    launch: unsafe extern "C" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
    #[allow(clippy::type_complexity)]
    program_create: unsafe extern "C" fn(
        *mut Handle,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    program_compile: unsafe extern "C" fn(Handle, c_int, *const *const c_char) -> c_int,
    program_ptx_size: unsafe extern "C" fn(Handle, *mut usize) -> c_int,
    program_ptx: unsafe extern "C" fn(Handle, *mut c_char) -> c_int,
    program_log_size: unsafe extern "C" fn(Handle, *mut usize) -> c_int,
    program_log: unsafe extern "C" fn(Handle, *mut c_char) -> c_int,
    program_destroy: unsafe extern "C" fn(*mut Handle) -> c_int,
    nvrtc_version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int,
}

/// Opens the first of `names` there is.
fn library(names: &[&str]) -> Result<Handle> {
    for name in names {
        let name = CString::new(*name).expect("a library name");
        // SAFETY: a NUL-terminated name; the library stays open for good.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if !handle.is_null() {
            return Ok(handle);
        }
    }
    Err(failed("open", format!("none of {names:?} is installed")))
}

impl Api {
    // Each symbol becomes the function its field says it is.
    #[allow(clippy::missing_transmute_annotations)]
    fn open() -> Result<Api> {
        let driver = library(&["libcuda.so.1", "libcuda.so"])?;
        let compiler = library(&[
            "libnvrtc.so",
            "libnvrtc.so.12",
            "/usr/local/cuda/lib64/libnvrtc.so",
        ])?;
        macro_rules! symbol {
            ($library:expr, $name:literal) => {{
                let name = concat!($name, "\0");
                // SAFETY: a NUL-terminated name and an open library.
                let found = unsafe { dlsym($library, name.as_ptr().cast()) };
                if found.is_null() {
                    return Err(failed("open", concat!("no ", $name)));
                }
                // SAFETY: the symbol is the C function of this name, whose
                // signature is the field's type.
                unsafe { std::mem::transmute::<Handle, _>(found) }
            }};
        }
        Ok(Api {
            init: symbol!(driver, "cuInit"),
            device_get: symbol!(driver, "cuDeviceGet"),
            device_name: symbol!(driver, "cuDeviceGetName"),
            ctx_create: symbol!(driver, "cuCtxCreate_v2"),
            ctx_set: symbol!(driver, "cuCtxSetCurrent"),
            ctx_destroy: symbol!(driver, "cuCtxDestroy_v2"),
            ctx_sync: symbol!(driver, "cuCtxSynchronize"),
            module_load: symbol!(driver, "cuModuleLoadData"),
            module_function: symbol!(driver, "cuModuleGetFunction"),
            host_alloc: symbol!(driver, "cuMemHostAlloc"),
            host_device: symbol!(driver, "cuMemHostGetDevicePointer_v2"),
            host_free: symbol!(driver, "cuMemFreeHost"),
            launch: symbol!(driver, "cuLaunchKernel"),
            program_create: symbol!(compiler, "nvrtcCreateProgram"),
            program_compile: symbol!(compiler, "nvrtcCompileProgram"),
            program_ptx_size: symbol!(compiler, "nvrtcGetPTXSize"),
            program_ptx: symbol!(compiler, "nvrtcGetPTX"),
            program_log_size: symbol!(compiler, "nvrtcGetProgramLogSize"),
            program_log: symbol!(compiler, "nvrtcGetProgramLog"),
            program_destroy: symbol!(compiler, "nvrtcDestroyProgram"),
            nvrtc_version: symbol!(compiler, "nvrtcVersion"),
        })
    }
}

/// The device's context, which every call is made in.
struct Context {
    api: Api,
    context: Handle,
}

// SAFETY: a CUDA context may be used from any thread that makes it
// current, which every entry into this module does first.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the last use of the context: every buffer and device
        // that held it is gone.
        unsafe { (self.api.ctx_destroy)(self.context) };
    }
}

fn check(code: c_int, what: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(failed(what, format!("error {code}")))
    }
}

impl Context {
    /// Makes the context this thread's.
    fn enter(&self) -> Result<()> {
        // SAFETY: a live context.
        check(unsafe { (self.api.ctx_set)(self.context) }, "context")
    }
}

/// Page-locked host memory the device reads and writes in place.
struct Memory {
    context: Arc<Context>,
    host: *mut c_void,
    device: u64,
}

impl Memory {
    fn new(context: &Arc<Context>, bytes: usize) -> Result<Memory> {
        /// The device is to see the memory too.
        const DEVICE_MAP: c_uint = 2;
        context.enter()?;
        let mut host = std::ptr::null_mut();
        // SAFETY: an out-pointer for the allocation.
        let code = unsafe { (context.api.host_alloc)(&mut host, bytes.max(4), DEVICE_MAP) };
        check(code, "alloc").map_err(|_| failed("alloc", format!("{bytes} bytes refused")))?;
        let mut device = 0u64;
        // SAFETY: memory just allocated with the device mapped in.
        let code = unsafe { (context.api.host_device)(&mut device, host, 0) };
        if let Err(error) = check(code, "alloc") {
            // SAFETY: allocated above, used by nothing.
            unsafe { (context.api.host_free)(host) };
            return Err(error);
        }
        Ok(Memory {
            context: Arc::clone(context),
            host,
            device,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        if self.context.enter().is_ok() {
            // SAFETY: allocated by `host_alloc`; no launch still uses it,
            // since a batch waits for its launches before it ends.
            unsafe { (self.context.api.host_free)(self.host) };
        }
    }
}

/// Memory both the processor and the kernels use: `len` floats.
pub struct Floats {
    memory: Memory,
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
        // SAFETY: host memory of at least `len` floats, page-aligned,
        // alive with `memory`.
        unsafe { std::slice::from_raw_parts(self.memory.host.cast::<f32>(), self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    fn slice_mut(&self) -> &mut [f32] {
        // SAFETY: as `get`; callers hold `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.memory.host.cast::<f32>(), self.len) }
    }

    pub fn get_mut(&mut self) -> &mut [f32] {
        self.slice_mut()
    }

    pub fn set(&mut self, values: &[f32]) {
        self.slice_mut()[..values.len()].copy_from_slice(values);
    }
}

/// Weights in device memory, read-only.
pub struct Weights {
    memory: Memory,
    len: usize,
}

impl Weights {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

// SAFETY: the memory is the host's, reached through `&self` and
// `&mut self` like any other; a batch has run to completion before `run`
// returns.
unsafe impl Send for Floats {}
unsafe impl Sync for Floats {}
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}

/// A compiled kernel.
#[derive(Clone, Copy)]
struct Kernel(Handle);

// SAFETY: a handle into a module the context keeps loaded, which any
// thread may launch once it has made the context its own.
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

pub struct Gpu {
    context: Arc<Context>,
    name: String,
    /// Each format's kernel, the alignment its weights need and its rows
    /// to a warp.
    /// For each format: the alignment its weights need, and its kernels
    /// by the fewest rows they are for.
    matvec: HashMap<Format, (usize, Vec<Built>)>,
    /// The kernel for batches, for each format it is built for.
    matmat: HashMap<Format, Kernel>,
    other: HashMap<&'static str, Kernel>,
    /// What a plain matrix is given for `ids` and `scales`.
    zero: Floats,
    one: Floats,
}

// SAFETY: kernels are handles into a module the context keeps loaded.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// Where the CUDA headers a kernel includes are.
fn include_path() -> String {
    let home = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    format!("-I{home}/include")
}

/// Compiles `source` after the common header and returns its kernels by
/// name. The PTX is kept in the cache directory under a hash of what was
/// compiled, and taken from there when it is already in it.
fn compile(context: &Context, source: &str, names: &[&str]) -> Result<Vec<Kernel>> {
    let api = &context.api;
    let what = names.first().copied().unwrap_or("kernels");
    let text = format!("{COMMON}\n{source}");
    let options = [include_path()];
    let cached = ptx_cache().map(|dir| {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: two out-pointers to `c_int`.
        unsafe {
            (api.nvrtc_version)(&mut major, &mut minor);
        }
        let mut key = format!("{major}.{minor}\0{text}");
        for option in &options {
            key.push('\0');
            key.push_str(option);
        }
        dir.join(format!("{:016x}.ptx", fnv1a(key.as_bytes())))
    });
    let module = cached
        .as_ref()
        .and_then(|path| std::fs::read(path).ok())
        .filter(|ptx| ptx.last() == Some(&0))
        .and_then(|ptx| load(api, &ptx, what).ok());
    let module = match module {
        Some(module) => module,
        None => {
            let ptx = nvrtc(api, &text, &options, what)?;
            let module = load(api, &ptx, what)?;
            if let Some(path) = &cached {
                keep(path, &ptx);
            }
            module
        }
    };
    names
        .iter()
        .map(|name| {
            let symbol = CString::new(*name).expect("a kernel name");
            let mut function = std::ptr::null_mut();
            // SAFETY: a loaded module and a NUL-terminated name.
            let code = unsafe { (api.module_function)(&mut function, module, symbol.as_ptr()) };
            check(code, name).map_err(|_| failed(name, "the source has no such kernel"))?;
            Ok(Kernel(function))
        })
        .collect()
}

/// `compile` for each of `jobs`, (source, kernel names), on as many
/// threads as there are processor cores: compiling is most of what opening
/// the device takes when the cache is empty, each source compiles on its
/// own, and the runtime compiler and the driver may be called from several
/// threads at once. The kernels in the jobs' order.
fn compile_all(
    context: &Context,
    jobs: &[(String, Vec<&'static str>)],
) -> Result<Vec<Vec<Kernel>>> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done: Vec<std::sync::OnceLock<Result<Vec<Kernel>>>> =
        jobs.iter().map(|_| std::sync::OnceLock::new()).collect();
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(jobs.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                // Modules load into the context, which is to be this
                // thread's first.
                let entered = context.enter();
                loop {
                    let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((source, names)) = jobs.get(job) else {
                        break;
                    };
                    let result = match &entered {
                        Ok(()) => compile(context, source, names),
                        Err(_) => Err(failed("open", "the context could not be entered")),
                    };
                    let _ = done[job].set(result);
                }
            });
        }
    });
    done.into_iter()
        .map(|result| result.into_inner().expect("every job is compiled"))
        .collect()
}

/// The PTX of `text`, NUL-terminated, from the runtime compiler.
fn nvrtc(api: &Api, text: &str, options: &[String], what: &str) -> Result<Vec<u8>> {
    let text = CString::new(text).map_err(|_| failed(what, "the source holds a NUL"))?;
    let options: Vec<CString> = options
        .iter()
        .map(|option| CString::new(option.as_str()).expect("an option"))
        .collect();
    let pointers: Vec<*const c_char> = options.iter().map(|option| option.as_ptr()).collect();
    let mut program = std::ptr::null_mut();
    // SAFETY: NUL-terminated strings that outlive the calls; `program` is
    // destroyed below whatever happens.
    unsafe {
        check(
            (api.program_create)(
                &mut program,
                text.as_ptr(),
                c"kernel.cu".as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            ),
            what,
        )?;
        let compiled = (api.program_compile)(program, pointers.len() as c_int, pointers.as_ptr());
        let result = if compiled != 0 {
            let mut len = 0usize;
            (api.program_log_size)(program, &mut len);
            let mut log = vec![0u8; len.max(1)];
            (api.program_log)(program, log.as_mut_ptr().cast());
            Err(failed(
                what,
                String::from_utf8_lossy(&log).trim_end_matches('\0'),
            ))
        } else {
            let mut len = 0usize;
            (api.program_ptx_size)(program, &mut len);
            let mut ptx = vec![0u8; len.max(1)];
            (api.program_ptx)(program, ptx.as_mut_ptr().cast());
            Ok(ptx)
        };
        (api.program_destroy)(&mut program);
        result
    }
}

/// Loads NUL-terminated PTX as a module, which is never unloaded.
fn load(api: &Api, ptx: &[u8], what: &str) -> Result<Handle> {
    debug_assert_eq!(ptx.last(), Some(&0));
    let mut module = std::ptr::null_mut();
    // SAFETY: NUL-terminated PTX that outlives the call.
    check(
        unsafe { (api.module_load)(&mut module, ptx.as_ptr().cast()) },
        what,
    )?;
    Ok(module)
}

/// Where compiled kernels are kept between runs: `llisp/ptx` in the
/// user's cache directory. None when there is no such directory to use.
fn ptx_cache() -> Option<std::path::PathBuf> {
    let base = match std::env::var_os("XDG_CACHE_HOME").filter(|dir| !dir.is_empty()) {
        Some(dir) => std::path::PathBuf::from(dir),
        None => std::path::PathBuf::from(std::env::var_os("HOME")?).join(".cache"),
    };
    Some(base.join("llisp").join("ptx"))
}

/// Writes PTX to the cache, whole or not at all: to a file of its own
/// first, then renamed into place. A cache that cannot be written is only
/// slower.
fn keep(path: &std::path::Path, ptx: &[u8]) {
    let Some(dir) = path.parent() else { return };
    let partial = path.with_extension(format!("{}.partial", std::process::id()));
    let written = std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&partial, ptx))
        .and_then(|()| std::fs::rename(&partial, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
}

/// The 64-bit FNV-1a hash: a name for a piece of source that is the same
/// from one build to the next.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl Gpu {
    /// Open the first device and compile every kernel.
    pub fn new() -> Result<Gpu> {
        Gpu::open(false)
    }

    /// The same. This layer has no half-precision kernels, so `half` is
    /// only taken for a device that needs none.
    pub fn open(half: bool) -> Result<Gpu> {
        if half {
            return Err(EngineError::NotImplemented(
                "half-precision tiles on a CUDA device",
            ));
        }
        let api = Api::open()?;
        let mut context = std::ptr::null_mut();
        let mut name = [0u8; 128];
        // SAFETY: out-pointers of the sizes the calls are told.
        unsafe {
            check((api.init)(0), "open")?;
            let mut device = 0;
            check((api.device_get)(&mut device, 0), "open")
                .map_err(|_| failed("open", "this machine has no CUDA device"))?;
            (api.device_name)(name.as_mut_ptr().cast(), name.len() as c_int, device);
            check((api.ctx_create)(&mut context, 0, device), "open")?;
        }
        let name = CStr::from_bytes_until_nul(&name)
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let context = Arc::new(Context { api, context });
        // Every source to compile, with the kernels to take from it, first;
        // then all of them at once, a source to a processor core. The
        // graph's and the vision encoder's take longest, and go first so as
        // not to be the last ones running.
        let graph = include_str!("../kernels/cuda/graph.cu");
        let vit = include_str!("../kernels/cuda/vit.cu");
        let mut jobs: Vec<(String, Vec<&'static str>)> = vec![
            (graph.to_string(), GRAPH.to_vec()),
            (vit.to_string(), VIT.to_vec()),
        ];
        // For each format and size: its fewest rows and rows to a warp,
        // and where its two kernels come from, as (job, kernel of that
        // job), and its kernel for batches, if any.
        type At = (usize, usize);
        type Place = (usize, usize, At, At, Option<At>);
        let mut places: Vec<Vec<Place>> = Vec::new();
        for kernel in MATVEC {
            // X_ALIGNED in common.cuh: the kernel for inputs anywhere, and
            // the one for inputs on boundaries of four floats; and each for
            // the rows to a warp it is built for.
            let rows_macro = kernel
                .name
                .trim_start_matches("matvec_")
                .to_ascii_uppercase();
            let source = |aligned: u8, rows: usize| {
                format!(
                    "#define X_ALIGNED {aligned}\n#define {rows_macro}_ROWS {rows}\n{}\n{}",
                    kernel.prelude, kernel.source
                )
            };
            // A source that never reads its inputs with X4 or X8 is the
            // same whatever X_ALIGNED says: once is enough.
            let reads = |what: &str| kernel.prelude.contains(what) || kernel.source.contains(what);
            let by_alignment = reads("X4(") || reads("X8(") || reads("X_ALIGNED");
            let sizes = match kernel.sizes {
                [] => &[(0, kernel.rows)][..],
                sizes => sizes,
            };
            let mut built = Vec::new();
            for &(from, rows) in sizes {
                let any = jobs.len();
                let batches = kernel.tiled && from == 0;
                if batches {
                    let source = format!("{}\n{MATMAT}", source(0, rows));
                    jobs.push((source, vec![kernel.name, "matmat"]));
                } else {
                    jobs.push((source(0, rows), vec![kernel.name]));
                }
                let aligned = if by_alignment {
                    jobs.push((source(1, rows), vec![kernel.name]));
                    (jobs.len() - 1, 0)
                } else {
                    (any, 0)
                };
                built.push((from, rows, (any, 0), aligned, batches.then_some((any, 1))));
            }
            places.push(built);
        }
        // OTHER's kernels, one job for each source they share.
        let mut other_at = Vec::new();
        for &(source, function) in OTHER {
            let job = match jobs.iter().position(|(text, _)| text == source) {
                Some(job) => job,
                None => {
                    jobs.push((source.to_string(), Vec::new()));
                    jobs.len() - 1
                }
            };
            other_at.push((job, jobs[job].1.len()));
            jobs[job].1.push(function);
        }
        let compiled = compile_all(&context, &jobs)?;
        let at = |(job, which): At| compiled[job][which];
        let mut matvec = HashMap::new();
        let mut matmat = HashMap::new();
        for (kernel, built) in MATVEC.iter().zip(places) {
            let built = built
                .into_iter()
                .map(|(from, rows, any, aligned, batches)| {
                    if let Some(batches) = batches {
                        matmat.insert(kernel.format, at(batches));
                    }
                    Built {
                        from,
                        rows,
                        any: at(any),
                        aligned: at(aligned),
                    }
                })
                .collect();
            matvec.insert(kernel.format, (kernel.align, built));
        }
        let mut other = HashMap::new();
        for (&(_, function), &place) in OTHER.iter().zip(&other_at) {
            other.insert(function, at(place));
        }
        for (&function, &kernel) in GRAPH.iter().zip(&compiled[0]) {
            other.insert(function, kernel);
        }
        for (&function, &kernel) in VIT.iter().zip(&compiled[1]) {
            other.insert(function, kernel);
        }
        let floats = |value: f32| -> Result<Floats> {
            let mut floats = Floats {
                memory: Memory::new(&context, 4)?,
                len: 1,
            };
            floats.set(&[value]);
            Ok(floats)
        };
        let (zero, one) = (floats(0.0)?, floats(1.0)?);
        Ok(Gpu {
            context,
            name,
            matvec,
            matmat,
            other,
            zero,
            one,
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
        self.name.clone()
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

    /// Whether the half-precision kernels were built: never, here.
    pub fn has_half(&self) -> bool {
        false
    }

    /// `len` floats, zeroed.
    pub fn floats(&self, len: usize) -> Result<Floats> {
        let mut floats = Floats {
            memory: Memory::new(&self.context, len * size_of::<f32>())?,
            len,
        };
        floats.get_mut().fill(0.0);
        Ok(floats)
    }

    /// Weights copied into device memory.
    pub fn weights_from(&self, bytes: &[u8]) -> Result<Weights> {
        let memory = Memory::new(&self.context, bytes.len())?;
        // SAFETY: fresh memory of at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), memory.host.cast::<u8>(), bytes.len());
        }
        Ok(Weights {
            memory,
            len: bytes.len(),
        })
    }

    /// `len` bytes at `start` of a mapping, copied into device memory: a
    /// mapped file is not memory this device can read in place.
    ///
    /// # Safety
    ///
    /// `base` must be the start of a mapping of at least `start + len`
    /// readable bytes.
    pub unsafe fn weights_in(
        &self,
        _owner: Arc<dyn Send + Sync>,
        base: *const u8,
        start: usize,
        len: usize,
    ) -> Result<Weights> {
        // SAFETY: the caller's contract.
        self.weights_from(unsafe { std::slice::from_raw_parts(base.add(start), len) })
    }

    /// Starts a batch: kernel runs that execute in order, on the device,
    /// and have all finished when the batch is run.
    pub fn batch(&self) -> Result<Batch<'_>> {
        self.context.enter()?;
        Ok(Batch {
            gpu: self,
            first_error: None,
        })
    }
}

/// Kernel runs in flight, in the order they were given.
pub struct Batch<'g> {
    gpu: &'g Gpu,
    /// The first launch that was refused.
    first_error: Option<EngineError>,
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        // Whatever was launched may still be using the caller's memory.
        // SAFETY: the context is current since the batch was made.
        unsafe { (self.gpu.context.api.ctx_sync)() };
    }
}

impl Batch<'_> {
    /// See [`Gpu::tiles`].
    pub fn tiles(&self, format: Format) -> bool {
        self.gpu.tiles(format)
    }

    /// Half-precision tiles are not built for this device.
    pub fn half(&mut self, _on: bool) {}

    fn launch(
        &mut self,
        kernel: Kernel,
        grid: (usize, usize, usize),
        threads: usize,
        arguments: &mut [*mut c_void],
        what: &str,
    ) {
        // SAFETY: `arguments` point at values of the kernel's parameter
        // types, which the driver copies before this returns; the memory
        // they name was checked by the caller and outlives the batch.
        let code = unsafe {
            (self.gpu.context.api.launch)(
                kernel.0,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                threads as c_uint,
                1,
                1,
                0,
                std::ptr::null_mut(),
                arguments.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if let (Err(error), None) = (check(code, what), &self.first_error) {
            self.first_error = Some(error);
        }
        if let Some(profile) = profile() {
            let started = std::time::Instant::now();
            // SAFETY: the context is current since the batch was made.
            unsafe { (self.gpu.context.api.ctx_sync)() };
            let mut profile = profile.lock().unwrap();
            let entry = profile.entry(what.to_string()).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += started.elapsed().as_secs_f64();
        }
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

    /// The same product for a batch of positions, in one launch: `x` and
    /// `y` are the first position's, and `shape` says where the others'
    /// are and, for expert weights, which experts each chose.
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
        // A profile tells the shapes apart.
        let label;
        let what = if profile().is_some() {
            label = format!("{} {rows}x{cols}", format.name());
            label.as_str()
        } else {
            format.name()
        };
        let (matrix, at) = weights;
        let gpu = self.gpu;
        let Some((align, built)) = gpu.matvec.get(&format) else {
            return Err(EngineError::NotImplemented(
                "a CUDA kernel for this weight format",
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
        let tiles = match gpu.matmat.get(&format) {
            Some(tiles) if shape.tiled => Some(*tiles),
            None if shape.tiled => {
                return Err(EngineError::NotImplemented(
                    "a CUDA kernel for batches in this weight format",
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
        let align = *align;
        if !(matrix.at() as usize + at).is_multiple_of(align) {
            return Err(failed(
                what,
                format!("weights must start on a multiple of {align} bytes"),
            ));
        }
        let mut params = MatvecParams {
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
        let float = size_of::<f32>() as u64;
        let mut w = matrix.at() + at as u64;
        let mut x_at = x.0.at() + x.1 as u64 * float;
        // Every input on a boundary of four floats, wherever the job table
        // sends a row.
        let sized = built
            .iter()
            .rev()
            .find(|built| rows >= built.from)
            .unwrap_or(&built[0]);
        let per_warp = sized.rows;
        let kernel = if x_at.is_multiple_of(4 * float)
            && x_stride.is_multiple_of(4)
            && shape.x_step.is_multiple_of(4)
        {
            sized.aligned
        } else {
            sized.any
        };
        let mut y_at = y.0.at() + y.1 as u64 * float;
        let mut ids_at = ids.at();
        let mut scales_at = scales.0.at() + scales.1 as u64 * float;
        let mut arguments: [*mut c_void; 6] = [
            (&raw mut w).cast(),
            (&raw mut x_at).cast(),
            (&raw mut y_at).cast(),
            (&raw mut params).cast(),
            (&raw mut ids_at).cast(),
            (&raw mut scales_at).cast(),
        ];
        match tiles {
            Some(tiles) => {
                let grid = (rows.div_ceil(TILE_ROWS), jobs, 1);
                self.launch(tiles, grid, TILE_THREADS, &mut arguments, what);
            }
            None => self.launch(
                kernel,
                ((rows.div_ceil(per_warp) * jobs).div_ceil(WARPS), 1, 1),
                WARPS * LANES,
                &mut arguments,
                what,
            ),
        }
        Ok(())
    }

    /// Runs one kernel of `graph.cu`. `m` and `c` are its working memory
    /// and constants, `extra` its two own buffers, and `params` its
    /// parameter struct as 32-bit words. It runs for each of `spread.0`
    /// positions, whose working memories are `spread.1` floats apart. The
    /// kernels trust their parameters: the caller answers for every
    /// offset in them.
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
        let function = self.gpu.other[kernel];
        let (depth, mut step) = (spread.0, spread.1 as u32);
        let mut m_at = m.at();
        let mut c_at = c.at();
        let mut extras = extra.map(|buffer| buffer.map_or(0, Bound::at));
        // A kernel's parameter struct is passed by value: these words are
        // its bytes.
        let mut arguments: [*mut c_void; 6] = [
            (&raw mut m_at).cast(),
            (&raw mut c_at).cast(),
            (&raw mut extras[0]).cast(),
            (&raw mut extras[1]).cast(),
            params.as_ptr().cast_mut().cast(),
            (&raw mut step).cast(),
        ];
        let (grid, threads) = match grid {
            // `control_down` finds its norms with four warps at once:
            // `DOWN_WARPS` in graph.cu; and so does `control_downs`.
            Grid::Groups(groups) if kernel.starts_with("control_down") => {
                ((groups, 1, depth), 4 * LANES)
            }
            // `attend_values` takes four value rows to a warp, when the
            // rows divide so: `VALUE_ROWS` in graph.cu.
            Grid::Groups(groups) if kernel == "attend_values" && groups.is_multiple_of(4) => {
                ((groups / 4, 1, depth), LANES)
            }
            Grid::Groups(groups) => ((groups, 1, depth), LANES),
            Grid::Wide { groups, threads } => ((groups, 1, depth), threads),
            Grid::Plane { width, height } => {
                ((width.div_ceil(FLAT), height.min(GRID_HEIGHT), depth), FLAT)
            }
            // `controls` takes three runs of `control`, and each its own
            // blocks: a block stages the rows of one gate.
            Grid::Threads(threads) if kernel == "controls" => {
                ((3 * (threads / 3).div_ceil(FLAT), 1, depth), FLAT)
            }
            Grid::Threads(threads) => ((threads.div_ceil(FLAT), 1, depth), FLAT),
        };
        self.launch(function, grid, threads, &mut arguments, kernel);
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
        let mut params = SituParams {
            experts: experts as u32,
            n_ff: n_ff as u32,
            beta,
            linear,
        };
        let (mut input_at, mut output_at) = (input.at(), output.at());
        let mut arguments: [*mut c_void; 3] = [
            (&raw mut input_at).cast(),
            (&raw mut output_at).cast(),
            (&raw mut params).cast(),
        ];
        self.flat("situ", &mut arguments, experts * n_ff);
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
        let mut params = MixParams {
            experts: experts as u32,
            width: width as u32,
        };
        let (mut input_at, mut weights_at, mut output_at) = (input.at(), weights.at(), output.at());
        let mut arguments: [*mut c_void; 4] = [
            (&raw mut input_at).cast(),
            (&raw mut weights_at).cast(),
            (&raw mut output_at).cast(),
            (&raw mut params).cast(),
        ];
        self.flat("weighted_sum", &mut arguments, width);
        Ok(())
    }

    /// Runs one of the kernels that work a value a thread, for `threads`
    /// values, in blocks of [`FLAT`].
    fn flat(&mut self, kernel: &'static str, arguments: &mut [*mut c_void], threads: usize) {
        if threads == 0 {
            return;
        }
        let function = self.gpu.other[kernel];
        self.launch(
            function,
            (threads.div_ceil(FLAT), 1, 1),
            FLAT,
            arguments,
            kernel,
        );
    }

    /// Waits for everything launched, and says whether it all ran.
    pub fn run(mut self) -> Result<()> {
        // SAFETY: the context is current since the batch was made.
        let waited = check(unsafe { (self.gpu.context.api.ctx_sync)() }, "run");
        match self.first_error.take() {
            Some(error) => Err(error),
            None => waited,
        }
    }
}

type Profile = std::sync::Mutex<std::collections::BTreeMap<String, (usize, f64)>>;

/// With `LLISP_PROFILE` set, every launch is waited for and its time kept
/// by kernel: slower in all, and it says where a batch's time goes.
fn profile() -> Option<&'static Profile> {
    static PROFILE: std::sync::OnceLock<Option<Profile>> = std::sync::OnceLock::new();
    PROFILE
        .get_or_init(|| std::env::var_os("LLISP_PROFILE").map(|_| Profile::default()))
        .as_ref()
}

/// Prints what [`profile`] gathered, the largest first, and forgets it.
pub fn print_profile() {
    let Some(profile) = profile() else { return };
    let mut rows: Vec<_> = std::mem::take(&mut *profile.lock().unwrap())
        .into_iter()
        .collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let all: f64 = rows.iter().map(|row| row.1.1).sum();
    eprintln!(
        "profile: {:.1} ms in {} launches",
        all * 1e3,
        rows.iter().map(|r| r.1.0).sum::<usize>()
    );
    for (what, (count, time)) in rows {
        eprintln!(
            "  {what:20} {count:7} launches {:9.2} ms {:5.1}%  {:7.1} us each",
            time * 1e3,
            100.0 * time / all,
            time * 1e6 / count as f64
        );
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;
