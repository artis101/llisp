//! The device layer: the small set of operations a device must provide to
//! run the models the project uses, and no more. Metal on Apple silicon is
//! first, CUDA on the Jetson's `sm_87` second.
//!
//! The trait holds only what a device can already do. Still to come, as
//! each gets a kernel and a correctness case: the other weight formats,
//! attention over the KV cache, norms, positions and expert routing.

use llisp_engine::{EngineError, Result};

/// A block of memory the device and the CPU both see. On the devices this
/// project targets the pages are the same, so handing data to a kernel
/// copies nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer(pub(crate) u32);

/// How a tensor's weights are stored. These are GGUF's tensor types, kept
/// bit for bit as the model file has them: a kernel decodes the format, and
/// nothing is requantised to suit a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    /// A half scale and 32 four-bit codes.
    Q4_0,
    /// A half scale and 64 two-bit codes.
    Q2_0,
    /// 64 four-bit floats (E2M1), with one UE4M3 scale per 16 of them.
    Nvfp4,
    /// 32 four-bit floats (E2M1), with one shared power-of-two scale.
    Mxfp4,
}

impl WeightFormat {
    pub const ALL: [WeightFormat; 4] = [
        WeightFormat::Q4_0,
        WeightFormat::Q2_0,
        WeightFormat::Nvfp4,
        WeightFormat::Mxfp4,
    ];

    /// The name GGUF tools print for this type.
    pub fn name(self) -> &'static str {
        match self {
            WeightFormat::Q4_0 => "q4_0",
            WeightFormat::Q2_0 => "q2_0",
            WeightFormat::Nvfp4 => "nvfp4",
            WeightFormat::Mxfp4 => "mxfp4",
        }
    }

    /// Weights per block. A row's length is a multiple of this.
    pub fn block_values(self) -> usize {
        match self {
            WeightFormat::Q4_0 | WeightFormat::Mxfp4 => 32,
            WeightFormat::Q2_0 | WeightFormat::Nvfp4 => 64,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            WeightFormat::Q4_0 => 2 + 16,
            WeightFormat::Q2_0 => 2 + 16,
            WeightFormat::Nvfp4 => 4 + 32,
            WeightFormat::Mxfp4 => 1 + 16,
        }
    }

    /// Bytes in a tensor of `rows` rows of `cols` weights.
    pub fn bytes(self, rows: usize, cols: usize) -> usize {
        rows * (cols / self.block_values()) * self.block_bytes()
    }
}

pub trait DeviceLayer {
    /// The device as it names itself, such as `Apple M4`.
    fn name(&self) -> String;

    /// Allocate `bytes` of shared memory, zeroed.
    fn alloc(&mut self, bytes: usize) -> Result<Buffer>;

    /// Give a buffer's memory back.
    fn free(&mut self, buffer: Buffer);

    /// A buffer's memory, in place.
    ///
    /// Every operation below finishes before it returns, and needs `&mut
    /// self`, so no kernel is running while one of these slices is alive.
    fn bytes(&self, buffer: Buffer) -> &[u8];

    fn bytes_mut(&mut self, buffer: Buffer) -> &mut [u8];

    /// Quantized weights times a vector of f32:
    /// `output[r] = sum over c of W[r][c] * input[c]`.
    ///
    /// `weights` holds `rows` rows of `cols` weights in `format`, row after
    /// row with no padding. `input` holds `cols` floats and `output`
    /// receives `rows` floats. A device without a kernel for `format`
    /// returns `NotImplemented`.
    fn matvec(
        &mut self,
        format: WeightFormat,
        weights: Buffer,
        rows: usize,
        cols: usize,
        input: Buffer,
        output: Buffer,
    ) -> Result<()>;
}

/// View shared memory as floats, in place.
pub fn floats(bytes: &[u8]) -> &[f32] {
    // SAFETY: every bit pattern is a valid f32.
    let (before, floats, _) = unsafe { bytes.align_to::<f32>() };
    assert!(
        before.is_empty(),
        "shared memory is at least 4-byte aligned"
    );
    floats
}

pub fn floats_mut(bytes: &mut [u8]) -> &mut [f32] {
    // SAFETY: every bit pattern is a valid f32, and a valid u8.
    let (before, floats, _) = unsafe { bytes.align_to_mut::<f32>() };
    assert!(
        before.is_empty(),
        "shared memory is at least 4-byte aligned"
    );
    floats
}

/// The Jetson's device layer. Not built yet.
pub struct Cuda;

const NO_CUDA: EngineError = EngineError::NotImplemented("cuda device layer");

impl DeviceLayer for Cuda {
    fn name(&self) -> String {
        "cuda".to_string()
    }

    fn alloc(&mut self, _: usize) -> Result<Buffer> {
        Err(NO_CUDA)
    }

    fn free(&mut self, _: Buffer) {}

    fn bytes(&self, _: Buffer) -> &[u8] {
        &[]
    }

    fn bytes_mut(&mut self, _: Buffer) -> &mut [u8] {
        &mut []
    }

    fn matvec(
        &mut self,
        _: WeightFormat,
        _: Buffer,
        _: usize,
        _: usize,
        _: Buffer,
        _: Buffer,
    ) -> Result<()> {
        Err(NO_CUDA)
    }
}

/// The device layer for the machine this was built for.
pub fn for_this_device() -> Result<Box<dyn DeviceLayer>> {
    #[cfg(target_os = "macos")]
    {
        Ok(Box::new(crate::metal::Metal::new()?))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(Box::new(Cuda))
    }
}
