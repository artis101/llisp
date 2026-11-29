//! The Metal device layer, for Apple silicon.
//!
//! Buffers use shared storage: the GPU and the CPU read the same pages, so
//! nothing is copied across the boundary. Kernels are compiled from the
//! source in `kernels/metal/` when the device is opened. That works on a Mac
//! with only the Command Line Tools; compiling them at build time instead
//! needs the full Xcode toolchain and is still to do.
//!
//! Fast math is off. It is Metal's default, and it changes results enough to
//! make a correctness check against a CPU reference meaningless.

use std::{collections::HashMap, ffi::c_void, ptr::NonNull};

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

use crate::device::{Buffer, DeviceLayer, WeightFormat};

// objc2-metal documents that `MTLCreateSystemDefaultDevice` needs this.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// Every weight format this device has a kernel for: the format, the shader
/// source, and the kernel's name in it. All of them take the same arguments:
/// weights, input, output and a [`MatvecParams`].
const MATVEC_KERNELS: [(WeightFormat, &str, &str); 4] = [
    (
        WeightFormat::Q4_0,
        include_str!("../kernels/metal/q4_0.metal"),
        "matvec_q4_0",
    ),
    (
        WeightFormat::Q2_0,
        include_str!("../kernels/metal/q2_0.metal"),
        "matvec_q2_0",
    ),
    (
        WeightFormat::Nvfp4,
        include_str!("../kernels/metal/nvfp4.metal"),
        "matvec_nvfp4",
    ),
    (
        WeightFormat::Mxfp4,
        include_str!("../kernels/metal/mxfp4.metal"),
        "matvec_mxfp4",
    ),
];

/// Must match `struct Params` in every matvec shader.
#[repr(C)]
struct MatvecParams {
    rows: u32,
    cols: u32,
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    matvec: HashMap<WeightFormat, Pipeline>,
    /// Buffers by handle. A freed slot is `None` and is reused.
    buffers: Vec<Option<Retained<ProtocolObject<dyn MTLBuffer>>>>,
}

fn failed(what: &str, why: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(format!("metal: {what}: {why}"))
}

impl Metal {
    /// Open the default device and compile the kernels.
    pub fn new() -> Result<Metal> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| failed("open", "this machine has no Metal device"))?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| failed("open", "no command queue"))?;
            let mut matvec = HashMap::new();
            for (format, source, function) in MATVEC_KERNELS {
                matvec.insert(format, compile(&device, source, function)?);
            }
            Ok(Metal {
                device,
                queue,
                matvec,
                buffers: Vec::new(),
            })
        })
    }

    fn buffer(&self, buffer: Buffer) -> &ProtocolObject<dyn MTLBuffer> {
        self.buffers
            .get(buffer.0 as usize)
            .and_then(Option::as_deref)
            .expect("a buffer handle is used only while it is allocated")
    }
}

/// Compile one kernel from source, with fast math off.
fn compile(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
    function: &str,
) -> Result<Pipeline> {
    let options = MTLCompileOptions::new();
    options.setMathMode(MTLMathMode::Safe);
    options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|error| failed(function, error.localizedDescription()))?;
    let entry = library
        .newFunctionWithName(&NSString::from_str(function))
        .ok_or_else(|| failed(function, "the source has no such kernel"))?;
    device
        .newComputePipelineStateWithFunction_error(&entry)
        .map_err(|error| failed(function, error.localizedDescription()))
}

impl DeviceLayer for Metal {
    fn name(&self) -> String {
        self.device.name().to_string()
    }

    fn alloc(&mut self, bytes: usize) -> Result<Buffer> {
        // Metal has no empty buffer; an empty request still gets a handle.
        let buffer = self
            .device
            .newBufferWithLength_options(bytes.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| failed("alloc", format!("{bytes} bytes refused")))?;
        let slot = match self.buffers.iter().position(Option::is_none) {
            Some(slot) => slot,
            None => {
                self.buffers.push(None);
                self.buffers.len() - 1
            }
        };
        self.buffers[slot] = Some(buffer);
        Ok(Buffer(slot as u32))
    }

    fn free(&mut self, buffer: Buffer) {
        if let Some(slot) = self.buffers.get_mut(buffer.0 as usize) {
            *slot = None;
        }
    }

    fn bytes(&self, buffer: Buffer) -> &[u8] {
        let buffer = self.buffer(buffer);
        // SAFETY: shared storage, so `contents` is CPU memory of `length`
        // bytes that lives as long as the buffer, which `&self` keeps alive.
        // Kernels run to completion inside `&mut self` calls, so the GPU is
        // not writing while this shared borrow exists.
        unsafe {
            std::slice::from_raw_parts(buffer.contents().cast::<u8>().as_ptr(), buffer.length())
        }
    }

    fn bytes_mut(&mut self, buffer: Buffer) -> &mut [u8] {
        let buffer = self.buffer(buffer);
        // SAFETY: as `bytes`, and `&mut self` makes this the only view.
        unsafe {
            std::slice::from_raw_parts_mut(buffer.contents().cast::<u8>().as_ptr(), buffer.length())
        }
    }

    fn matvec(
        &mut self,
        format: WeightFormat,
        weights: Buffer,
        rows: usize,
        cols: usize,
        input: Buffer,
        output: Buffer,
    ) -> Result<()> {
        // The kernel trusts these sizes, so they are checked here.
        let what = format.name();
        let bad = |why: String| Err(failed(what, why));
        let Some(pipeline) = self.matvec.get(&format) else {
            return Err(EngineError::NotImplemented(
                "a Metal kernel for this weight format",
            ));
        };
        if !cols.is_multiple_of(format.block_values()) {
            return bad(format!(
                "{cols} columns is not a multiple of {}",
                format.block_values()
            ));
        }
        let (Ok(rows32), Ok(cols32)) = (u32::try_from(rows), u32::try_from(cols)) else {
            return bad(format!("{rows} x {cols} is too large"));
        };
        let need = [
            ("weights", weights, format.bytes(rows, cols)),
            ("input", input, cols * size_of::<f32>()),
            ("output", output, rows * size_of::<f32>()),
        ];
        for (name, buffer, bytes) in need {
            let have = self.buffer(buffer).length();
            if have < bytes {
                return bad(format!("{name} holds {have} bytes, needs {bytes}"));
            }
        }
        if rows == 0 {
            return Ok(());
        }

        let params = MatvecParams {
            rows: rows32,
            cols: cols32,
        };
        autoreleasepool(|_| {
            let command = self
                .queue
                .commandBuffer()
                .ok_or_else(|| failed(what, "no command buffer"))?;
            let encoder = command
                .computeCommandEncoder()
                .ok_or_else(|| failed(what, "no encoder"))?;
            encoder.setComputePipelineState(pipeline);
            // SAFETY: the buffers are alive and at least as long as the
            // kernel reads or writes, checked above; the indices match the
            // kernel's `[[buffer(n)]]`; `setBytes` copies `params` now.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(self.buffer(weights)), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(self.buffer(input)), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(self.buffer(output)), 0, 2);
                encoder.setBytes_length_atIndex(
                    NonNull::from(&params).cast::<c_void>(),
                    size_of::<MatvecParams>(),
                    3,
                );
            }
            let group = pipeline.maxTotalThreadsPerThreadgroup().min(rows).max(1);
            encoder.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: rows,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: group,
                    height: 1,
                    depth: 1,
                },
            );
            encoder.endEncoding();
            command.commit();
            command.waitUntilCompleted();
            if command.status() != MTLCommandBufferStatus::Completed {
                let why = command
                    .error()
                    .map(|error| error.localizedDescription().to_string())
                    .unwrap_or_else(|| "the command buffer did not complete".to_string());
                return Err(failed(what, why));
            }
            Ok(())
        })
    }
}

/// Each kernel against blocks written out by hand from ggml's structs, with
/// the weights they hold worked out by hand beside them. Nothing here calls
/// a decoder, so a kernel and a reference that misread a format the same
/// way would still fail.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{floats, floats_mut};

    /// One matvec on fresh buffers. The output starts as NaN, so a row the
    /// kernel never writes is seen.
    fn run(
        device: &mut Metal,
        format: WeightFormat,
        weights: &[u8],
        rows: usize,
        cols: usize,
        input: &[f32],
    ) -> Vec<f32> {
        let w = device.alloc(weights.len()).unwrap();
        let x = device.alloc(cols * size_of::<f32>()).unwrap();
        let y = device.alloc(rows * size_of::<f32>()).unwrap();
        device.bytes_mut(w).copy_from_slice(weights);
        floats_mut(device.bytes_mut(x)).copy_from_slice(input);
        floats_mut(device.bytes_mut(y)).fill(f32::NAN);
        device.matvec(format, w, rows, cols, x, y).unwrap();
        let output = floats(device.bytes(y)).to_vec();
        for buffer in [w, x, y] {
            device.free(buffer);
        }
        output
    }

    /// Multiply `weights` by all ones, by a ramp, and by a one-hot vector
    /// for every column, and compare each output row with the same product
    /// over `expected`, the matrix as plain floats. A one-hot input picks
    /// out one weight per row, so every weight is checked on its own.
    fn check(format: WeightFormat, weights: &[u8], rows: usize, cols: usize, expected: &[f32]) {
        assert_eq!(weights.len(), format.bytes(rows, cols));
        assert_eq!(expected.len(), rows * cols);
        let mut device = Metal::new().expect("this Mac has a Metal device");

        let mut inputs = vec![
            ("ones".to_string(), vec![1.0f32; cols]),
            (
                "ramp".to_string(),
                (0..cols).map(|c| (c + 1) as f32).collect(),
            ),
        ];
        for c in 0..cols {
            let mut one_hot = vec![0.0f32; cols];
            one_hot[c] = 1.0;
            inputs.push((format!("one-hot {c}"), one_hot));
        }

        for (name, input) in &inputs {
            let output = run(&mut device, format, weights, rows, cols, input);
            for (r, got) in output.iter().enumerate() {
                let terms = expected[r * cols..][..cols]
                    .iter()
                    .zip(input)
                    .map(|(w, x)| f64::from(*w) * f64::from(*x));
                let want: f64 = terms.clone().sum();
                let size: f64 = terms.map(f64::abs).sum();
                // A kernel sums in f32 in its own order, so a sum is given
                // room. A single weight has nothing to round and must be
                // exact.
                let room = if name.starts_with("one-hot") {
                    0.0
                } else {
                    1e-6 * size
                };
                assert!(
                    (f64::from(*got) - want).abs() <= room,
                    "{}, {name}, row {r}: got {got}, want {want}",
                    format.name()
                );
            }
        }
    }

    /// `N` weights of `low` then `N` of `high`: what one byte repeated `N`
    /// times holds in the two 4-bit-float formats, where the low nibbles
    /// come first.
    fn halves<const N: usize>(low: f32, high: f32) -> Vec<f32> {
        [vec![low; N], vec![high; N]].concat()
    }

    // block_q2_0: `ggml_half d; uint8_t qs[QK2_0 / 4];` with QK2_0 = 64.
    // Value j is bits 2 * (j % 4) of byte j / 4, and a weight is
    // (code - 1) * d.

    #[test]
    fn q2_0_block_written_by_hand() {
        #[rustfmt::skip]
        let block: [u8; 18] = [
            // d = 0x3C40, low byte first: 1 + 64/1024 = 1.0625.
            0x40, 0x3C,
            // 0x1B = 00 01 10 11, so its codes are 3, 2, 1, 0 from the low
            // bits up. 0xE4 = 11 10 01 00: 0, 1, 2, 3. 0x8D = 10 00 11 01:
            // 1, 3, 0, 2. 0x72 = 01 11 00 10: 2, 0, 3, 1.
            0x1B, 0xE4, 0x8D, 0x72,
            0xE4, 0xE4, 0x1B, 0x1B,
            0x8D, 0x72, 0x72, 0x8D,
            // Four of the same code each: 0, 1, 2, 3.
            0x00, 0x55, 0xAA, 0xFF,
        ];
        // code - 1 for each of the 64 values, four to a byte.
        #[rustfmt::skip]
        let units: [f32; 64] = [
            2.0, 1.0, 0.0, -1.0,   -1.0, 0.0, 1.0, 2.0,
            0.0, 2.0, -1.0, 1.0,   1.0, -1.0, 2.0, 0.0,
            -1.0, 0.0, 1.0, 2.0,   -1.0, 0.0, 1.0, 2.0,
            2.0, 1.0, 0.0, -1.0,   2.0, 1.0, 0.0, -1.0,
            0.0, 2.0, -1.0, 1.0,   1.0, -1.0, 2.0, 0.0,
            1.0, -1.0, 2.0, 0.0,   0.0, 2.0, -1.0, 1.0,
            -1.0, -1.0, -1.0, -1.0,   0.0, 0.0, 0.0, 0.0,
            1.0, 1.0, 1.0, 1.0,   2.0, 2.0, 2.0, 2.0,
        ];
        let expected = units.map(|unit| unit * 1.0625);
        check(WeightFormat::Q2_0, &block, 1, 64, &expected);
    }

    #[test]
    fn q2_0_rows_and_blocks_are_found() {
        // 3 rows of 2 blocks. Each block is a scale and one byte 16 times,
        // so all its 64 weights are the same: (the half's two bytes, the
        // byte, the weight).
        let blocks: [([u8; 2], u8, f32); 6] = [
            ([0x00, 0x3C], 0xAA, 1.0),  // d = 1, code 2: +d
            ([0x00, 0x40], 0xFF, 4.0),  // d = 2, code 3: +2d
            ([0x00, 0x38], 0x00, -0.5), // d = 0.5, code 0: -d
            ([0x00, 0x44], 0x55, 0.0),  // d = 4, code 1: 0
            ([0x00, 0xC0], 0xAA, -2.0), // d = -2, code 2: +d
            ([0x00, 0x34], 0xFF, 0.5),  // d = 0.25, code 3: +2d
        ];
        let mut weights = Vec::new();
        let mut expected = Vec::new();
        for (d, codes, weight) in blocks {
            weights.extend(d);
            weights.extend([codes; 16]);
            expected.extend([weight; 64]);
        }
        check(WeightFormat::Q2_0, &weights, 3, 128, &expected);
    }

    // block_mxfp4: `uint8_t e; uint8_t qs[QK_MXFP4/2];` with QK_MXFP4 = 32.
    // The low nibble of byte j is value j and the high nibble is value
    // j + 16. A code is a sign bit over three bits that pick one of
    // 0, 0.5, 1, 1.5, 2, 3, 4, 6, and a weight is that times 2^(e - 127).

    #[test]
    fn mxfp4_block_written_by_hand() {
        #[rustfmt::skip]
        let block: [u8; 17] = [
            // e = 126: a scale of 2^-1.
            126,
            // Low nibbles count 0 to 15, so the first 16 values are every
            // code in order. High nibbles are 5, 9, 14, 2, 7, 0, 11, 12,
            // then 3, 15, 1, 8, 6, 13, 4, 10.
            0x50, 0x91, 0xE2, 0x23, 0x74, 0x05, 0xB6, 0xC7,
            0x38, 0xF9, 0x1A, 0x8B, 0x6C, 0xDD, 0x4E, 0xAF,
        ];
        #[rustfmt::skip]
        let e2m1: [f32; 32] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            3.0, -0.5, -4.0, 1.0, 6.0, 0.0, -1.5, -2.0,
            1.5, -6.0, 0.5, -0.0, 4.0, -3.0, 2.0, -1.0,
        ];
        let expected = e2m1.map(|value| value * 0.5);
        check(WeightFormat::Mxfp4, &block, 1, 32, &expected);
    }

    #[test]
    fn mxfp4_rows_and_blocks_are_found() {
        // 3 rows of 2 blocks, 17 bytes each, so most start at an odd
        // address. Each block is an exponent and one byte 16 times: (e, the
        // byte, the weight in its low nibble, the weight in its high one).
        let blocks: [(u8, u8, f32, f32); 6] = [
            (127, 0x21, 0.5, 1.0),           // scale 1; codes 1 and 2
            (130, 0x9F, -48.0, -4.0),        // scale 8; 15 is -6, 9 is -0.5
            (120, 0x47, 0.046875, 0.015625), // scale 1/128; 7 is 6, 4 is 2
            (127, 0x00, 0.0, 0.0),           // scale 1; all zero
            (128, 0xB3, 3.0, -3.0),          // scale 2; 3 is 1.5, 11 is -1.5
            (125, 0x65, 0.75, 1.0),          // scale 1/4; 5 is 3, 6 is 4
        ];
        let mut weights = Vec::new();
        let mut expected = Vec::new();
        for (e, codes, low, high) in blocks {
            weights.push(e);
            weights.extend([codes; 16]);
            expected.extend(halves::<16>(low, high));
        }
        check(WeightFormat::Mxfp4, &weights, 3, 64, &expected);
    }

    // block_nvfp4: `uint8_t d[4]; uint8_t qs[32];`, 64 values in four
    // sub-blocks of 16. Sub-block s has scale d[s] and bytes 8s to 8s + 7;
    // the low nibble of its byte j is its value j and the high nibble its
    // value 8 + j. Codes are as in MXFP4. A scale has four exponent bits x
    // over three mantissa bits m, and is m * 2^-9 when x is 0 and
    // (1 + m/8) * 2^(x - 7) otherwise.

    #[test]
    fn nvfp4_block_written_by_hand() {
        #[rustfmt::skip]
        let block: [u8; 36] = [
            // 0x38 = 0111 000: 2^0 = 1. 0x44 = 1000 100: 1.5 * 2 = 3.
            // 0x04 = 0000 100: 4 * 2^-9 = 1/128. 0x31 = 0110 001:
            // 1.125 / 2 = 0.5625.
            0x38, 0x44, 0x04, 0x31,
            // Low nibbles 0 to 7; high nibbles 5, 9, 14, 2, 7, 0, 11, 12.
            0x50, 0x91, 0xE2, 0x23, 0x74, 0x05, 0xB6, 0xC7,
            // Low nibbles 8 to 15; high nibbles 3, 15, 1, 8, 6, 13, 4, 10.
            0x38, 0xF9, 0x1A, 0x8B, 0x6C, 0xDD, 0x4E, 0xAF,
            // The second eight again, then the first.
            0x38, 0xF9, 0x1A, 0x8B, 0x6C, 0xDD, 0x4E, 0xAF,
            0x50, 0x91, 0xE2, 0x23, 0x74, 0x05, 0xB6, 0xC7,
        ];
        #[rustfmt::skip]
        let first: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            3.0, -0.5, -4.0, 1.0, 6.0, 0.0, -1.5, -2.0,
        ];
        #[rustfmt::skip]
        let second: [f32; 16] = [
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            1.5, -6.0, 0.5, -0.0, 4.0, -3.0, 2.0, -1.0,
        ];
        let expected = [
            first.to_vec(),
            second.map(|value| value * 3.0).to_vec(),
            second.map(|value| value / 128.0).to_vec(),
            first.map(|value| value * 0.5625).to_vec(),
        ]
        .concat();
        check(WeightFormat::Nvfp4, &block, 1, 64, &expected);
    }

    #[test]
    fn nvfp4_rows_and_blocks_are_found() {
        // 2 rows of 2 blocks. Each block is four scales and one byte 32
        // times: (the scale bytes, what they mean, the byte, the values in
        // its low and high nibbles).
        //
        // The second block holds the scales ggml treats specially: 0x00
        // and 0x7F, the NaN pattern, are both 0, and 0xFF has its top bit
        // ignored, leaving 1.875 * 2^8 = 480. The last is what the pinned
        // ggml does, not a promise: its source marks it to be rejected.
        let blocks = [
            (
                [0x38, 0x40, 0x30, 0x28],
                [1.0, 2.0, 0.5, 0.25],
                0x21,
                0.5,
                1.0,
            ),
            (
                [0x00, 0x7F, 0xFF, 0x38],
                [0.0, 0.0, 480.0, 1.0],
                0x21,
                0.5,
                1.0,
            ),
            (
                [0x3C, 0x38, 0x38, 0x38],
                [1.5, 1.0, 1.0, 1.0],
                0x9F,
                -6.0,
                -0.5,
            ),
            (
                [0x38, 0x38, 0x38, 0x47],
                [1.0, 1.0, 1.0, 3.75],
                0x47,
                6.0,
                2.0,
            ),
        ];
        let mut weights = Vec::new();
        let mut expected = Vec::new();
        for (d, scales, codes, low, high) in blocks {
            weights.extend(d);
            weights.extend([codes; 32]);
            for scale in scales {
                expected.extend(halves::<8>(low * scale, high * scale));
            }
        }
        check(WeightFormat::Nvfp4, &weights, 2, 128, &expected);
    }

    #[test]
    fn sizes_the_kernels_cannot_trust_are_refused() {
        let mut device = Metal::new().expect("this Mac has a Metal device");
        let vector = device.alloc(64 * size_of::<f32>()).unwrap();
        let short = device.alloc(8 * size_of::<f32>()).unwrap();
        let output = device.alloc(2 * size_of::<f32>()).unwrap();
        // (format, columns that are not whole blocks)
        let cases = [
            (WeightFormat::Q2_0, [32, 96]),
            (WeightFormat::Nvfp4, [32, 65]),
            (WeightFormat::Mxfp4, [16, 48]),
        ];
        for (format, ragged) in cases {
            let cols = format.block_values();
            // Weights for exactly one row of one block.
            let one = device.alloc(format.block_bytes()).unwrap();
            for cols in ragged {
                assert!(device.matvec(format, one, 1, cols, vector, output).is_err());
            }
            // Weights too short for two rows, or for two blocks.
            assert!(device.matvec(format, one, 2, cols, vector, output).is_err());
            assert!(
                device
                    .matvec(format, one, 1, 2 * cols, vector, output)
                    .is_err()
            );
            // An input or an output too short.
            assert!(device.matvec(format, one, 1, cols, short, output).is_err());
            let two = device.alloc(2 * format.block_bytes()).unwrap();
            let single = device.alloc(size_of::<f32>()).unwrap();
            assert!(device.matvec(format, two, 2, cols, vector, single).is_err());
            // The same buffers at the right size are accepted.
            assert!(device.matvec(format, one, 1, cols, vector, output).is_ok());
            assert!(device.matvec(format, two, 2, cols, vector, output).is_ok());
            for buffer in [one, two, single] {
                device.free(buffer);
            }
        }
    }
}
