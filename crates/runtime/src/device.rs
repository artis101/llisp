//! The device layer: the small set of operations a device must provide to
//! run the models the project uses, and no more. Metal on the Mac mini M4 is
//! first, CUDA on the Jetson's `sm_87` second.

use llisp_engine::Result;

/// A tensor in device memory. The same pages are visible to the CPU, so
/// crossing between Rust and a kernel copies nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Buffer {
    pub id: u32,
    pub bytes: u64,
}

pub trait DeviceLayer {
    fn name(&self) -> &'static str;

    /// Bytes of memory shared between this device and the CPU.
    fn shared_memory(&self) -> Result<u64>;

    /// 4-bit weights times activations.
    fn quantized_matmul(&mut self, weights: Buffer, input: Buffer, output: Buffer) -> Result<()>;

    /// Attention over the KV cache, with the mask carried as an indexed bias.
    fn flash_attention(&mut self, query: Buffer, kv: Buffer, output: Buffer) -> Result<()>;

    fn norm(&mut self, input: Buffer, output: Buffer) -> Result<()>;

    /// Rotary positions. Three axes, so visual tokens can carry
    /// (time, row, column).
    fn rope(&mut self, input: Buffer, positions: Buffer, output: Buffer) -> Result<()>;

    /// Pick the experts for each token of a mixture-of-experts layer.
    fn moe_route(&mut self, input: Buffer, routes: Buffer) -> Result<()>;
}

macro_rules! unbuilt_device {
    ($module:ident, $type:ident, $name:literal) => {
        pub mod $module {
            use llisp_engine::{EngineError, Result};

            use super::{Buffer, DeviceLayer};

            pub struct $type;

            const UNBUILT: EngineError = EngineError::NotImplemented(concat!($name, " kernels"));

            impl DeviceLayer for $type {
                fn name(&self) -> &'static str {
                    $name
                }

                fn shared_memory(&self) -> Result<u64> {
                    Err(UNBUILT)
                }

                fn quantized_matmul(&mut self, _: Buffer, _: Buffer, _: Buffer) -> Result<()> {
                    Err(UNBUILT)
                }

                fn flash_attention(&mut self, _: Buffer, _: Buffer, _: Buffer) -> Result<()> {
                    Err(UNBUILT)
                }

                fn norm(&mut self, _: Buffer, _: Buffer) -> Result<()> {
                    Err(UNBUILT)
                }

                fn rope(&mut self, _: Buffer, _: Buffer, _: Buffer) -> Result<()> {
                    Err(UNBUILT)
                }

                fn moe_route(&mut self, _: Buffer, _: Buffer) -> Result<()> {
                    Err(UNBUILT)
                }
            }
        }
    };
}

unbuilt_device!(metal, Metal, "metal");
unbuilt_device!(cuda, Cuda, "cuda");
