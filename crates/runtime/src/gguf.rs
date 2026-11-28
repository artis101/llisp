//! GGUF is the model format, so existing quantized files and projectors
//! load as they are. The reader comes with the runtime; this pins down what
//! it must accept.

/// The first four bytes of every GGUF file.
pub const MAGIC: [u8; 4] = *b"GGUF";

/// Tensor types the runtime reads. The Orin repack is `Q4_0` weights with
/// `F16` control tensors; the projector is `Q8_0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorType {
    F16,
    Q4_0,
    Q8_0,
}

/// Quantization of the KV cache. `Q4_0` is the default: the same speed as
/// `Q8_0` at half the memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvType {
    #[default]
    Q4_0,
    Q8_0,
}
