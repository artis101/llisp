//! GGUF is the model format, so existing quantized files and projectors
//! load as they are. This is the reader: it parses the header region of a
//! file (the header, the metadata and every tensor's info) and works out
//! where each tensor's bytes are. Tensor data is never read here unless a
//! caller asks for a tensor, or part of one, which is a seek and a read.
//!
//! The layout is taken from llama.cpp at commit
//! `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`: the description at the top of
//! `ggml/include/gguf.h`, the reader in `ggml/src/gguf.cpp`
//! (`gguf_init_from_reader`), and `docs/gguf.md` in ggml. Tensor type
//! numbers are `enum ggml_type` in `ggml/include/ggml.h`, and each type's
//! name and block come from `type_traits` in `ggml/src/ggml.c` and the
//! block structs in `ggml/src/ggml-common.h`.
//!
//! ```text
//! 1. File magic "GGUF" (4 bytes).
//! 2. File version (uint32_t).
//! 3. Number of ggml tensors in file (int64_t).
//! 4. Number of key-value-pairs in file (int64_t).
//! 5. For each KV pair:
//!   1. The key (string).
//!   2. The value type (gguf_type).
//!   3a. If the value type is GGUF_TYPE_ARRAY:
//!     1. The type of the array (gguf_type).
//!     2. The number of elements in the array (uint64_t).
//!     3. The binary representation of each element in the array.
//!   3b. Otherwise:
//!     1. The binary representation of the value.
//! 6. For each ggml tensor:
//!   1. The tensor name (string).
//!   2. The number of dimensions of the tensor (uint32_t).
//!   3. For each dimension:
//!     1. The size of the tensor in the dimension (int64_t).
//!   4. The tensor data type (ggml_type).
//!   5. The tensor data offset in the tensor data binary blob (uint64_t).
//! 7. The tensor data binary blob (optional, aligned).
//!
//! Strings are serialized as the string length (uint64_t) followed by the
//! C string without the null terminator.
//! All enums are stored as int32_t.
//! All bool values are stored as int8_t.
//! If the special key "general.alignment" (uint32_t) is defined it is used
//! for alignment, otherwise GGUF_DEFAULT_ALIGNMENT is used.
//! ```
//!
//! Everything is little-endian. A file is held to the same rules as
//! `gguf.cpp` holds it to, so a file this reader accepts is one llama.cpp
//! would load: tensor offsets must follow one another with only alignment
//! padding between, and the last tensor must end inside the file.

use std::{
    fmt,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use crate::device::WeightFormat;

/// The first four bytes of every GGUF file.
pub const MAGIC: [u8; 4] = *b"GGUF";

/// The newest file version this reader accepts (`GGUF_VERSION`). Version 2
/// has the same layout; version 1 is refused, as llama.cpp refuses it.
pub const VERSION: u32 = 3;

/// `GGUF_DEFAULT_ALIGNMENT`: what the data section and every tensor are
/// aligned to when the file has no `general.alignment`.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// The metadata key that overrides [`DEFAULT_ALIGNMENT`].
pub const ALIGNMENT_KEY: &str = "general.alignment";

/// `GGML_MAX_DIMS`.
pub const MAX_DIMS: usize = 4;

/// `GGML_MAX_NAME`: a tensor name is shorter than this.
const MAX_NAME: usize = 64;

/// `GGUF_MAX_STRING_LENGTH` and `GGUF_MAX_ARRAY_ELEMENTS`.
const MAX_STRING: u64 = 1024 * 1024 * 1024;
const MAX_ARRAY: u64 = 1024 * 1024 * 1024;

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

/// Why a file could not be read. Reading never panics on a file's contents.
#[derive(Debug)]
pub enum GgufError {
    /// The operating system refused: the file is missing, unreadable, ...
    Io(std::io::Error),
    /// The first four bytes are not `GGUF`.
    NotGguf([u8; 4]),
    /// The file ends before the named part does.
    Truncated(String),
    /// The file is a GGUF file that breaks the format's rules.
    Invalid(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::Io(error) => write!(f, "gguf: {error}"),
            GgufError::NotGguf(magic) => {
                let shown: String = magic
                    .iter()
                    .map(|&byte| {
                        if byte.is_ascii_graphic() {
                            byte as char
                        } else {
                            '?'
                        }
                    })
                    .collect();
                write!(f, "gguf: not a GGUF file: it starts with `{shown}`")
            }
            GgufError::Truncated(what) => write!(f, "gguf: the file ends inside {what}"),
            GgufError::Invalid(why) => write!(f, "gguf: {why}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(error: std::io::Error) -> Self {
        GgufError::Io(error)
    }
}

pub type Result<T> = std::result::Result<T, GgufError>;

fn invalid<T>(why: impl Into<String>) -> Result<T> {
    Err(GgufError::Invalid(why.into()))
}

/// One of ggml's tensor types: its number in a file, the name ggml prints
/// for it, and its block. A tensor's first dimension is a whole number of
/// blocks, and a tensor of `n` values takes `n / block_values * block_bytes`
/// bytes. Unquantized types are a block of one value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgmlType {
    pub number: u32,
    pub name: &'static str,
    pub block_values: u64,
    pub block_bytes: u64,
}

/// `QK_K`, the block of the K-quants and their relatives.
const QK_K: u64 = 256;

/// Every type a file may hold: (number, `type_name`, `blck_size`,
/// `type_size`), from `enum ggml_type` and `type_traits`. The sizes are the
/// `static_assert`s on the block structs in `ggml-common.h`, written out the
/// same way. Numbers 4, 5, 31 to 33 and 36 to 38 were removed from ggml and
/// are not here, so a file using one is refused, as `gguf.cpp` refuses a
/// type whose block size is 0.
const GGML_TYPES: [(u32, &str, u64, u64); 36] = [
    (0, "f32", 1, 4),
    (1, "f16", 1, 2),
    (2, "q4_0", 32, 2 + 32 / 2),
    (3, "q4_1", 32, 2 * 2 + 32 / 2),
    (6, "q5_0", 32, 2 + 4 + 32 / 2),
    (7, "q5_1", 32, 2 * 2 + 4 + 32 / 2),
    (8, "q8_0", 32, 2 + 32),
    (9, "q8_1", 32, 2 * 2 + 32),
    (10, "q2_K", QK_K, 2 * 2 + QK_K / 16 + QK_K / 4),
    (11, "q3_K", QK_K, 2 + QK_K / 4 + QK_K / 8 + 12),
    (12, "q4_K", QK_K, 2 * 2 + 12 + QK_K / 2),
    (13, "q5_K", QK_K, 2 * 2 + 12 + QK_K / 2 + QK_K / 8),
    (14, "q6_K", QK_K, 2 + QK_K / 16 + 3 * QK_K / 4),
    (15, "q8_K", QK_K, 4 + QK_K + QK_K / 16 * 2),
    (16, "iq2_xxs", QK_K, 2 + QK_K / 8 * 2),
    (17, "iq2_xs", QK_K, 2 + QK_K / 8 * 2 + QK_K / 32),
    (18, "iq3_xxs", QK_K, 2 + 3 * (QK_K / 8)),
    (19, "iq1_s", QK_K, 2 + QK_K / 8 + QK_K / 16),
    (20, "iq4_nl", 32, 2 + 32 / 2),
    (21, "iq3_s", QK_K, 2 + 13 * (QK_K / 32) + QK_K / 64),
    (22, "iq2_s", QK_K, 2 + QK_K / 4 + QK_K / 16),
    (23, "iq4_xs", QK_K, 2 + 2 + QK_K / 64 + QK_K / 2),
    (24, "i8", 1, 1),
    (25, "i16", 1, 2),
    (26, "i32", 1, 4),
    (27, "i64", 1, 8),
    (28, "f64", 1, 8),
    (29, "iq1_m", QK_K, QK_K / 8 + QK_K / 16 + QK_K / 32),
    (30, "bf16", 1, 2),
    (
        34,
        "tq1_0",
        QK_K,
        2 + QK_K / 64 + (QK_K - 4 * QK_K / 64) / 5,
    ),
    (35, "tq2_0", QK_K, 2 + QK_K / 4),
    (39, "mxfp4", 32, 1 + 32 / 2),
    (40, "nvfp4", 64, 64 / 16 + 64 / 2),
    (41, "q1_0", 128, 2 + 128 / 8),
    (42, "q2_0", 64, 2 + 64 / 4),
    (43, "f8_e4m3", 1, 1),
];

impl GgmlType {
    /// The type with this number in a file, if ggml has one.
    pub fn from_number(number: u32) -> Option<GgmlType> {
        GGML_TYPES.iter().find(|(n, ..)| *n == number).map(
            |&(number, name, block_values, block_bytes)| GgmlType {
                number,
                name,
                block_values,
                block_bytes,
            },
        )
    }

    /// The format the device layer knows this type as, if a kernel family
    /// exists for it. Every other type is known by number and name only.
    pub fn format(self) -> Option<WeightFormat> {
        match self.number {
            2 => Some(WeightFormat::Q4_0),
            39 => Some(WeightFormat::Mxfp4),
            40 => Some(WeightFormat::Nvfp4),
            42 => Some(WeightFormat::Q2_0),
            _ => None,
        }
    }
}

/// A metadata value a caller can ask for. Integers of every width are
/// widened; an array is stepped over and only its element type and length
/// are kept.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    Array { element: &'static str, len: u64 },
}

impl Value {
    /// The value as an unsigned integer, when it is a non-negative integer.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U64(value) => Some(*value),
            Value::I64(value) => u64::try_from(*value).ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::I64(value) => Some(*value),
            Value::U64(value) => i64::try_from(*value).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F64(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(value) => Some(value),
            _ => None,
        }
    }
}

/// One tensor's entry in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// Sizes in ggml's order, as the file has them: `dims[0]` is the
    /// innermost, contiguous dimension (one row of blocks), and each later
    /// dimension repeats everything before it. One to four entries, or
    /// none for a scalar.
    pub dims: Vec<u64>,
    /// The tensor type: its number in the file, ggml's name, its block.
    pub kind: GgmlType,
    /// Where the data starts, counted from the start of the data section.
    pub offset: u64,
    /// Where the data starts, counted from the start of the file.
    pub start: u64,
    /// How many bytes the data takes, without the padding after it.
    pub bytes: u64,
}

impl TensorInfo {
    /// The device format, when the type has one.
    pub fn format(&self) -> Option<WeightFormat> {
        self.kind.format()
    }

    /// The size of dimension `axis`, which is 1 past the last one stored,
    /// as in ggml's `ne`.
    pub fn dim(&self, axis: usize) -> u64 {
        self.dims.get(axis).copied().unwrap_or(1)
    }

    /// The number of values.
    pub fn elements(&self) -> u64 {
        // Checked when the file was opened.
        self.dims.iter().product()
    }

    /// One past the last byte of the data, counted from the start of the
    /// file.
    pub fn end(&self) -> u64 {
        self.start + self.bytes
    }
}

/// An open GGUF file: what its header region says, and a handle for reading
/// tensor bytes on request.
#[derive(Debug)]
pub struct Gguf {
    path: PathBuf,
    file: File,
    /// The file's version: 2 or 3.
    pub version: u32,
    /// What the data section and each tensor in it are aligned to.
    pub alignment: u64,
    /// Where the data section starts, which is also how many bytes
    /// [`Gguf::open`] read through.
    pub data_start: u64,
    /// The size of the whole file.
    pub file_bytes: u64,
    /// Every key and value, in file order.
    pub metadata: Vec<(String, Value)>,
    /// Every tensor, in file order.
    pub tensors: Vec<TensorInfo>,
}

impl Gguf {
    /// Open a file and read its header region: everything before the tensor
    /// data. The data itself is not read.
    pub fn open(path: impl AsRef<Path>) -> Result<Gguf> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_bytes = file.metadata()?.len();
        let mut reader = Reader {
            file: BufReader::with_capacity(1 << 16, file),
            at: 0,
            len: file_bytes,
        };

        let magic: [u8; 4] = reader.array("the magic")?;
        if magic != MAGIC {
            return Err(GgufError::NotGguf(magic));
        }
        let version = reader.u32("the version")?;
        // A big-endian file's version reads as a number with an empty low
        // half; `gguf.cpp` tells the two apart the same way.
        if version != 0 && version & 0xffff == 0 {
            return invalid(format!(
                "version {version:#x}: this looks like a big-endian file, which is not read"
            ));
        }
        if !(2..=VERSION).contains(&version) {
            return invalid(format!(
                "version {version} is not read, only 2 and {VERSION}"
            ));
        }
        let tensor_count = reader.count("the tensor count", 24)?;
        // A pair is at least a key length, one key byte, a type and a byte.
        let pair_count = reader.count("the metadata count", 14)?;

        let mut metadata: Vec<(String, Value)> = Vec::new();
        for index in 0..pair_count {
            let key = reader.string(&format!("the key of metadata pair {index}"))?;
            if key.is_empty() {
                return invalid(format!("metadata pair {index} has an empty key"));
            }
            if metadata.iter().any(|(seen, _)| *seen == key) {
                return invalid(format!("metadata key `{key}` appears twice"));
            }
            let (kind, value) = reader.value(&key)?;
            if key == ALIGNMENT_KEY && kind != UINT32 {
                return invalid(format!(
                    "`{ALIGNMENT_KEY}` must be stored as a uint32, not as a {}",
                    VALUE_TYPES[kind as usize].1
                ));
            }
            metadata.push((key, value));
        }

        let alignment = match metadata.iter().find(|(key, _)| key == ALIGNMENT_KEY) {
            None => DEFAULT_ALIGNMENT,
            Some((_, Value::U64(alignment))) if alignment.is_power_of_two() => *alignment,
            Some((_, value)) => {
                return invalid(format!(
                    "`{ALIGNMENT_KEY}` must be a power of two, not {value:?}"
                ));
            }
        };

        let mut tensors: Vec<TensorInfo> = Vec::new();
        for index in 0..tensor_count {
            let name = reader.string(&format!("the name of tensor {index}"))?;
            if name.len() >= MAX_NAME {
                return invalid(format!(
                    "tensor {index} has a name of {} bytes, and the limit is {}",
                    name.len(),
                    MAX_NAME - 1
                ));
            }
            let dim_count = reader.u32(&format!("the dimension count of `{name}`"))? as usize;
            if dim_count > MAX_DIMS {
                return invalid(format!(
                    "tensor `{name}` has {dim_count} dimensions, and the limit is {MAX_DIMS}"
                ));
            }
            let mut dims = Vec::with_capacity(dim_count);
            let mut elements = 1u64;
            for axis in 0..dim_count {
                let size = reader.i64(&format!("dimension {axis} of `{name}`"))?;
                let Ok(size) = u64::try_from(size) else {
                    return invalid(format!("tensor `{name}` has a dimension of {size}"));
                };
                // `gguf.cpp` wants the product to fit an int64.
                elements = match elements.checked_mul(size) {
                    Some(elements) if i64::try_from(elements).is_ok() => elements,
                    _ => return invalid(format!("tensor `{name}` has too many values to count")),
                };
                dims.push(size);
            }
            let number = reader.i32(&format!("the type of `{name}`"))?;
            let Some(kind) = u32::try_from(number).ok().and_then(GgmlType::from_number) else {
                return invalid(format!(
                    "tensor `{name}` has type {number}, which ggml does not have"
                ));
            };
            let row = dims.first().copied().unwrap_or(1);
            if !row.is_multiple_of(kind.block_values) {
                return invalid(format!(
                    "tensor `{name}` of type {} has {row} values per row, not a multiple of its \
                     block of {}",
                    kind.name, kind.block_values
                ));
            }
            // `ggml_nbytes`, for a tensor laid out as `gguf.cpp` lays it
            // out: whole blocks, row after row.
            let Some(bytes) = (elements / kind.block_values).checked_mul(kind.block_bytes) else {
                return invalid(format!("tensor `{name}` is too large to address"));
            };
            let offset = reader.u64(&format!("the offset of `{name}`"))?;
            if tensors.iter().any(|tensor| tensor.name == name) {
                return invalid(format!("tensor name `{name}` appears twice"));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                kind,
                offset,
                start: 0,
                bytes,
            });
        }

        // The data section starts at the next multiple of the alignment,
        // and only exists when there are tensors.
        let overflow = || GgufError::Invalid("the data section is too large to address".into());
        let data_start = if tensors.is_empty() {
            reader.at
        } else {
            pad(reader.at, alignment).ok_or_else(overflow)?
        };
        if data_start > file_bytes {
            return Err(GgufError::Truncated(
                "the padding before the tensor data".to_string(),
            ));
        }

        // Each tensor starts where the one before it ended, padded. This is
        // `gguf.cpp`'s rule, and it makes every byte range a checked fact:
        // one wrong block size above and the offsets stop agreeing.
        let mut expected = 0u64;
        for tensor in &mut tensors {
            if tensor.offset != expected {
                return invalid(format!(
                    "tensor `{}` has offset {}, expected {expected}",
                    tensor.name, tensor.offset
                ));
            }
            tensor.start = data_start.checked_add(tensor.offset).ok_or_else(overflow)?;
            let end = tensor
                .start
                .checked_add(tensor.bytes)
                .ok_or_else(overflow)?;
            if end > file_bytes {
                return Err(GgufError::Truncated(format!(
                    "the data of tensor `{}`, which ends at byte {end} of a file of {file_bytes}",
                    tensor.name
                )));
            }
            expected = expected
                .checked_add(pad(tensor.bytes, alignment).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
        }

        Ok(Gguf {
            path,
            file: reader.file.into_inner(),
            version,
            alignment,
            data_start,
            file_bytes,
            metadata,
            tensors,
        })
    }

    /// The file this was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// A metadata value by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    /// A string value by key; `None` when missing or not a string.
    pub fn string(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    /// A non-negative integer value by key.
    pub fn integer(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }

    /// A tensor's entry by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    /// Fill `into` with a tensor's bytes starting `offset` bytes into its
    /// data: one seek and one read of exactly `into.len()` bytes. A range
    /// that leaves the tensor is refused.
    pub fn read_at(&self, tensor: &TensorInfo, offset: u64, into: &mut [u8]) -> Result<()> {
        let inside = offset
            .checked_add(into.len() as u64)
            .is_some_and(|end| end <= tensor.bytes);
        if !inside || tensor.end() > self.file_bytes {
            return invalid(format!(
                "{} bytes at offset {offset} are not inside tensor `{}` of {} bytes",
                into.len(),
                tensor.name,
                tensor.bytes
            ));
        }
        let mut file = &self.file;
        file.seek(SeekFrom::Start(tensor.start + offset))?;
        file.read_exact(into)?;
        Ok(())
    }

    /// The whole of one tensor's data.
    pub fn read(&self, tensor: &TensorInfo) -> Result<Vec<u8>> {
        let Ok(bytes) = usize::try_from(tensor.bytes) else {
            return invalid(format!("tensor `{}` does not fit in memory", tensor.name));
        };
        let mut data = vec![0u8; bytes];
        self.read_at(tensor, 0, &mut data)?;
        Ok(data)
    }
}

/// `GGML_PAD`: `value` rounded up to a multiple of `alignment`, a power of
/// two.
fn pad(value: u64, alignment: u64) -> Option<u64> {
    Some(value.checked_add(alignment - 1)? & !(alignment - 1))
}

/// `enum gguf_type`: (number, name, bytes of one value). A string and an
/// array have no fixed size.
const VALUE_TYPES: [(u32, &str, u64); 13] = [
    (0, "uint8", 1),
    (1, "int8", 1),
    (2, "uint16", 2),
    (3, "int16", 2),
    (4, "uint32", 4),
    (5, "int32", 4),
    (6, "float32", 4),
    (7, "bool", 1),
    (8, "string", 0),
    (9, "array", 0),
    (10, "uint64", 8),
    (11, "int64", 8),
    (12, "float64", 8),
];
const UINT32: u32 = 4;
const STRING: u32 = 8;
const ARRAY: u32 = 9;

/// The header region, read front to back. Every read is checked against the
/// length of the file first, so a length field that lies cannot make this
/// allocate or wait for bytes that are not there.
struct Reader {
    file: BufReader<File>,
    at: u64,
    len: u64,
}

impl Reader {
    /// Fail unless `bytes` more bytes exist.
    fn need(&self, bytes: u64, what: &str) -> Result<()> {
        if bytes > self.len - self.at {
            return Err(GgufError::Truncated(what.to_string()));
        }
        Ok(())
    }

    fn array<const N: usize>(&mut self, what: &str) -> Result<[u8; N]> {
        self.need(N as u64, what)?;
        let mut bytes = [0u8; N];
        self.file.read_exact(&mut bytes)?;
        self.at += N as u64;
        Ok(bytes)
    }

    fn skip(&mut self, bytes: u64, what: &str) -> Result<()> {
        self.need(bytes, what)?;
        // A seek inside the buffer costs nothing, and a long one reads
        // nothing: this is how a large array is stepped over.
        let step = i64::try_from(bytes).map_err(|_| GgufError::Truncated(what.to_string()))?;
        self.file.seek_relative(step)?;
        self.at += bytes;
        Ok(())
    }

    fn u8(&mut self, what: &str) -> Result<u8> {
        Ok(u8::from_le_bytes(self.array(what)?))
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array(what)?))
    }

    fn i32(&mut self, what: &str) -> Result<i32> {
        Ok(i32::from_le_bytes(self.array(what)?))
    }

    fn u64(&mut self, what: &str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array(what)?))
    }

    fn i64(&mut self, what: &str) -> Result<i64> {
        Ok(i64::from_le_bytes(self.array(what)?))
    }

    /// One of the header's two counts: an int64 that is not negative and
    /// not more than the rest of the file could hold at `least` bytes each.
    fn count(&mut self, what: &str, least: u64) -> Result<u64> {
        let count = self.i64(what)?;
        let Ok(count) = u64::try_from(count) else {
            return invalid(format!("{what} is {count}"));
        };
        if count > (self.len - self.at) / least {
            return Err(GgufError::Truncated(format!(
                "its {count} entries, going by {what}"
            )));
        }
        Ok(count)
    }

    fn string_len(&mut self, what: &str) -> Result<u64> {
        let len = self.u64(what)?;
        if len > MAX_STRING {
            return invalid(format!("{what} is a string of {len} bytes"));
        }
        self.need(len, what)?;
        Ok(len)
    }

    fn string(&mut self, what: &str) -> Result<String> {
        let len = self.string_len(what)?;
        let mut bytes = vec![0u8; len as usize];
        self.file.read_exact(&mut bytes)?;
        self.at += len;
        // ggml does not check the encoding, so a stray byte is shown as
        // such, not treated as an error.
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// The value of metadata pair `key`: its type, then the value. An array
    /// is stepped over. Returns the type as stored, with the value.
    fn value(&mut self, key: &str) -> Result<(u32, Value)> {
        let what = format!("the value of `{key}`");
        let kind = self.value_type(key)?;
        if kind != ARRAY {
            return Ok((kind, self.scalar(kind, &what)?));
        }
        let element = self.value_type(key)?;
        let len = self.u64(&what)?;
        if element == ARRAY {
            return invalid(format!("`{key}` is an array of arrays"));
        }
        if len > MAX_ARRAY {
            return invalid(format!("`{key}` is an array of {len} elements"));
        }
        let (_, name, size) = VALUE_TYPES[element as usize];
        if element == STRING {
            // Each string says its own length, so each is stepped over in
            // turn. At least a length each must still be in the file.
            if len > (self.len - self.at) / 8 {
                return Err(GgufError::Truncated(what));
            }
            for _ in 0..len {
                let bytes = self.string_len(&what)?;
                self.skip(bytes, &what)?;
            }
        } else {
            let Some(bytes) = len.checked_mul(size) else {
                return Err(GgufError::Truncated(what));
            };
            self.skip(bytes, &what)?;
        }
        Ok((ARRAY, Value::Array { element: name, len }))
    }

    fn value_type(&mut self, key: &str) -> Result<u32> {
        let number = self.i32(&format!("the type of `{key}`"))?;
        match u32::try_from(number) {
            Ok(kind) if (kind as usize) < VALUE_TYPES.len() => Ok(kind),
            _ => invalid(format!("`{key}` has value type {number}, which GGUF lacks")),
        }
    }

    fn scalar(&mut self, kind: u32, what: &str) -> Result<Value> {
        Ok(match kind {
            0 => Value::U64(self.u8(what)?.into()),
            1 => Value::I64(i8::from_le_bytes(self.array(what)?).into()),
            2 => Value::U64(u16::from_le_bytes(self.array(what)?).into()),
            3 => Value::I64(i16::from_le_bytes(self.array(what)?).into()),
            4 => Value::U64(self.u32(what)?.into()),
            5 => Value::I64(self.i32(what)?.into()),
            6 => Value::F64(f32::from_le_bytes(self.array(what)?).into()),
            7 => Value::Bool(self.u8(what)? != 0),
            STRING => Value::String(self.string(what)?),
            10 => Value::U64(self.u64(what)?),
            11 => Value::I64(self.i64(what)?),
            12 => Value::F64(f64::from_le_bytes(self.array(what)?)),
            _ => return invalid(format!("{what} has a type with no value")),
        })
    }
}

/// Metadata arrays. [`Gguf::open`] steps over them, since most are large and
/// few are wanted; these read one on request by walking the metadata of the
/// file again. The tokenizer's vocabulary is the caller.
impl Gguf {
    /// The elements of an array of strings, as the bytes the file holds
    /// (ggml does not check their encoding). `None` when the key is missing;
    /// an error when it is something other than an array of strings.
    pub fn string_array(&self, key: &str) -> Result<Option<Vec<Vec<u8>>>> {
        let Some((mut reader, element, len)) = self.array_at(key)? else {
            return Ok(None);
        };
        if element != STRING {
            return invalid(format!(
                "`{key}` is an array of {}, not of strings",
                VALUE_TYPES[element as usize].1
            ));
        }
        let what = format!("the value of `{key}`");
        // At least a length each must still be in the file.
        if len > (reader.len - reader.at) / 8 {
            return Err(GgufError::Truncated(what));
        }
        let mut strings = Vec::with_capacity(len as usize);
        for _ in 0..len {
            let bytes = reader.string_len(&what)?;
            let mut string = vec![0u8; bytes as usize];
            reader.file.read_exact(&mut string)?;
            reader.at += bytes;
            strings.push(string);
        }
        Ok(Some(strings))
    }

    /// The elements of an array of integers of any width. `None` when the
    /// key is missing; an error when it is not an array of integers.
    pub fn integer_array(&self, key: &str) -> Result<Option<Vec<i64>>> {
        let Some((mut reader, element, len)) = self.array_at(key)? else {
            return Ok(None);
        };
        let (_, name, size) = VALUE_TYPES[element as usize];
        if !matches!(element, 0..=5 | 10 | 11) {
            return invalid(format!("`{key}` is an array of {name}, not of integers"));
        }
        let what = format!("the value of `{key}`");
        if len > (reader.len - reader.at) / size {
            return Err(GgufError::Truncated(what));
        }
        let mut integers = Vec::with_capacity(len as usize);
        for _ in 0..len {
            let Some(integer) = reader.scalar(element, &what)?.as_i64() else {
                return invalid(format!("`{key}` holds an integer too large to use"));
            };
            integers.push(integer);
        }
        Ok(Some(integers))
    }

    /// A reader standing at the first element of the array stored under
    /// `key`, with the element type and the element count.
    fn array_at(&self, key: &str) -> Result<Option<(Reader, u32, u64)>> {
        match self.get(key) {
            None => return Ok(None),
            Some(Value::Array { .. }) => {}
            Some(_) => return invalid(format!("`{key}` is not an array")),
        }
        let file = File::open(&self.path)?;
        let len = file.metadata()?.len();
        let mut reader = Reader {
            file: BufReader::with_capacity(1 << 16, file),
            at: 0,
            len,
        };
        // The magic, the version and the two counts.
        let _: [u8; 24] = reader.array("the header")?;
        for _ in 0..self.metadata.len() {
            let name = reader.string("a metadata key")?;
            if name != key {
                reader.value(&name)?;
                continue;
            }
            let what = format!("the value of `{key}`");
            if reader.value_type(key)? != ARRAY {
                break;
            }
            let element = reader.value_type(key)?;
            let len = reader.u64(&what)?;
            if element == ARRAY || len > MAX_ARRAY {
                break;
            }
            return Ok(Some((reader, element, len)));
        }
        // The file is not the one that was opened.
        invalid(format!("`{key}` is no longer where it was in the file"))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    /// A GGUF file written out by hand, field by field as `gguf.h` lists
    /// them, so the reader is checked against the layout and not against a
    /// writer that shares its mistakes.
    #[derive(Default)]
    struct Bytes(Vec<u8>);

    impl Bytes {
        fn raw(mut self, bytes: &[u8]) -> Self {
            self.0.extend_from_slice(bytes);
            self
        }
        fn u32(self, value: u32) -> Self {
            self.raw(&value.to_le_bytes())
        }
        fn u64(self, value: u64) -> Self {
            self.raw(&value.to_le_bytes())
        }
        fn string(self, value: &str) -> Self {
            self.u64(value.len() as u64).raw(value.as_bytes())
        }
        /// A key and its value type.
        fn key(self, key: &str, kind: u32) -> Self {
            self.string(key).u32(kind)
        }
        fn tensor(self, name: &str, dims: &[u64], kind: u32, offset: u64) -> Self {
            let mut bytes = self.string(name).u32(dims.len() as u32);
            for dim in dims {
                bytes = bytes.u64(*dim);
            }
            bytes.u32(kind).u64(offset)
        }
        /// Zeros up to the next multiple of `alignment`.
        fn pad(mut self, alignment: usize) -> Self {
            while !self.0.len().is_multiple_of(alignment) {
                self.0.push(0);
            }
            self
        }
        fn header(tensors: u64, pairs: u64) -> Self {
            Bytes::default().raw(b"GGUF").u32(3).u64(tensors).u64(pairs)
        }
    }

    /// A file in a directory of its own under the system's temporary
    /// directory, removed when dropped.
    struct Temp(PathBuf);

    impl Temp {
        fn new(test: &str, bytes: &[u8]) -> Temp {
            let dir =
                std::env::temp_dir().join(format!("llisp-gguf-{}-{test}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("model.gguf");
            fs::write(&path, bytes).unwrap();
            Temp(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(self.0.parent().unwrap());
        }
    }

    fn open(test: &str, bytes: &[u8]) -> Result<Gguf> {
        let temp = Temp::new(test, bytes);
        Gguf::open(&temp.0)
    }

    /// Data for a tensor: `len` bytes counting up from `first`.
    fn ramp(first: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| first.wrapping_add(i as u8)).collect()
    }

    /// Three tensors behind metadata of every kind, with the default
    /// alignment. Returns the bytes and where the data section starts.
    fn sample() -> (Vec<u8>, usize) {
        let header = Bytes::header(3, 10)
            .key("general.architecture", 8)
            .string("inkling2_loop")
            .key("a.u8", 0)
            .raw(&[200])
            .key("a.i16", 3)
            .raw(&(-300i16).to_le_bytes())
            .key("a.u32", 4)
            .u32(2304)
            .key("a.f32", 6)
            .raw(&1.5f32.to_le_bytes())
            .key("a.bool", 7)
            .raw(&[1])
            // An array of strings, each with its own length.
            .key("tokens", 9)
            .u32(8)
            .u64(3)
            .string("a")
            .string("")
            .string("three")
            // An array of fixed-size values.
            .key("scores", 9)
            .u32(6)
            .u64(5)
            .raw(&[0xEE; 20])
            .key("a.i64", 11)
            .raw(&(-5i64).to_le_bytes())
            .key("a.f64", 12)
            .raw(&0.25f64.to_le_bytes())
            // 2 experts of 3 rows of 64 values in Q2_0: 6 blocks of 18.
            .tensor("blk.0.ffn_down_exps.weight", &[64, 3, 2], 42, 0)
            // 5 floats: 20 bytes, so the next tensor needs 12 of padding.
            .tensor("bias", &[5], 0, 128)
            // 2 rows of 32 values in MXFP4: 2 blocks of 17.
            .tensor("last", &[32, 2], 39, 160);
        assert!(
            !header.0.len().is_multiple_of(32),
            "the sample must need padding before its data"
        );
        let header = header.pad(32);
        let data_start = header.0.len();
        let file = header
            .raw(&ramp(1, 108))
            .pad(32)
            .raw(&ramp(100, 20))
            .pad(32)
            .raw(&ramp(200, 34));
        (file.0, data_start)
    }

    #[test]
    fn a_file_written_by_hand_reads_back() {
        let (bytes, data_start) = sample();
        let temp = Temp::new("reads-back", &bytes);
        let gguf = Gguf::open(&temp.0).unwrap();

        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.alignment, 32);
        assert_eq!(gguf.data_start, data_start as u64);
        assert_eq!(gguf.file_bytes, bytes.len() as u64);
        assert_eq!(gguf.path(), temp.0);

        assert_eq!(gguf.string("general.architecture"), Some("inkling2_loop"));
        assert_eq!(gguf.integer("a.u8"), Some(200));
        assert_eq!(gguf.get("a.i16"), Some(&Value::I64(-300)));
        assert_eq!(gguf.integer("a.i16"), None);
        assert_eq!(gguf.integer("a.u32"), Some(2304));
        assert_eq!(gguf.get("a.f32").and_then(Value::as_f64), Some(1.5));
        assert_eq!(gguf.get("a.bool").and_then(Value::as_bool), Some(true));
        assert_eq!(gguf.get("a.i64").and_then(Value::as_i64), Some(-5));
        assert_eq!(gguf.get("a.f64").and_then(Value::as_f64), Some(0.25));
        assert_eq!(gguf.get("missing"), None);
        assert_eq!(gguf.string("a.u32"), None);
        assert_eq!(gguf.metadata.len(), 10);

        // The arrays were stepped over: what follows them was read right.
        assert_eq!(
            gguf.get("tokens"),
            Some(&Value::Array {
                element: "string",
                len: 3
            })
        );
        assert_eq!(
            gguf.get("scores"),
            Some(&Value::Array {
                element: "float32",
                len: 5
            })
        );

        let names: Vec<&str> = gguf.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["blk.0.ffn_down_exps.weight", "bias", "last"]);

        let exps = gguf.tensor("blk.0.ffn_down_exps.weight").unwrap();
        assert_eq!(exps.dims, [64, 3, 2]);
        assert_eq!((exps.dim(2), exps.dim(3)), (2, 1));
        assert_eq!(exps.kind.number, 42);
        assert_eq!(exps.kind.name, "q2_0");
        assert_eq!(exps.format(), Some(WeightFormat::Q2_0));
        assert_eq!(exps.elements(), 384);
        assert_eq!((exps.offset, exps.bytes), (0, 108));
        assert_eq!(exps.start, data_start as u64);

        let bias = gguf.tensor("bias").unwrap();
        assert_eq!((bias.kind.number, bias.kind.name), (0, "f32"));
        assert_eq!(bias.format(), None);
        assert_eq!((bias.offset, bias.bytes), (128, 20));
        assert_eq!(bias.start, data_start as u64 + 128);

        let last = gguf.tensor("last").unwrap();
        assert_eq!(last.format(), Some(WeightFormat::Mxfp4));
        assert_eq!((last.offset, last.bytes), (160, 34));
        assert_eq!(last.end(), bytes.len() as u64);

        // Whole tensors, and they are the bytes that were written.
        assert_eq!(gguf.read(exps).unwrap(), ramp(1, 108));
        assert_eq!(gguf.read(bias).unwrap(), ramp(100, 20));
        assert_eq!(gguf.read(last).unwrap(), ramp(200, 34));

        // Part of one: the second expert is the second half.
        let mut expert = [0u8; 54];
        gguf.read_at(exps, 54, &mut expert).unwrap();
        assert_eq!(expert.to_vec(), ramp(55, 54));
        // Reads are independent of the order they are made in.
        let mut first = [0u8; 4];
        gguf.read_at(exps, 0, &mut first).unwrap();
        assert_eq!(first, [1, 2, 3, 4]);

        // A range that leaves the tensor is refused, not read from the
        // padding or the next tensor.
        assert!(gguf.read_at(exps, 55, &mut expert).is_err());
        assert!(gguf.read_at(bias, u64::MAX, &mut first).is_err());
    }

    #[test]
    fn the_alignment_key_moves_the_data() {
        // One byte of data per tensor, so everything else is padding.
        let header = Bytes::header(2, 1)
            .key(ALIGNMENT_KEY, 4)
            .u32(64)
            .tensor("a", &[1], 24, 0)
            .tensor("b", &[3], 24, 64)
            .pad(64);
        let data_start = header.0.len() as u64;
        let file = header.raw(&[7]).pad(64).raw(&[8, 9, 10]);
        let temp = Temp::new("alignment", &file.0);
        let gguf = Gguf::open(&temp.0).unwrap();
        assert_eq!(gguf.alignment, 64);
        assert_eq!(gguf.data_start, data_start);
        assert_eq!(gguf.data_start % 64, 0);
        let b = gguf.tensor("b").unwrap();
        assert_eq!(b.start, data_start + 64);
        assert_eq!(gguf.read(b).unwrap(), [8, 9, 10]);

        // With the default alignment the same offsets are wrong.
        let file = Bytes::header(2, 0)
            .tensor("a", &[1], 24, 0)
            .tensor("b", &[3], 24, 64)
            .pad(32)
            .raw(&[0; 128]);
        let error = open("alignment-default", &file.0).unwrap_err();
        assert!(matches!(error, GgufError::Invalid(_)), "{error}");

        // An alignment must be a power of two, and a uint32.
        for (kind, value) in [
            (4u32, 48u32.to_le_bytes().to_vec()),
            (10, 32u64.to_le_bytes().to_vec()),
        ] {
            let file = Bytes::header(0, 1).key(ALIGNMENT_KEY, kind).raw(&value);
            let error = open("alignment-bad", &file.0).unwrap_err();
            assert!(matches!(error, GgufError::Invalid(_)), "{error}");
        }
    }

    #[test]
    fn a_file_with_no_tensors_has_no_padding() {
        let file = Bytes::header(0, 1).key("k", 7).raw(&[0]);
        let temp = Temp::new("no-tensors", &file.0);
        let gguf = Gguf::open(&temp.0).unwrap();
        assert_eq!(gguf.data_start, file.0.len() as u64);
        assert!(gguf.tensors.is_empty());
        assert_eq!(gguf.get("k"), Some(&Value::Bool(false)));
    }

    #[test]
    fn a_file_cut_anywhere_is_an_error_not_a_panic() {
        let (bytes, _) = sample();
        // Every prefix of the file: inside the magic, a key, a skipped
        // array, a tensor entry, the padding, each tensor's data.
        for len in 0..bytes.len() {
            let error = open("cut", &bytes[..len]).unwrap_err();
            assert!(
                matches!(error, GgufError::Truncated(_)),
                "cut to {len} bytes: {error}"
            );
        }
        assert!(open("cut", &bytes).is_ok());
    }

    #[test]
    fn what_is_not_gguf_is_refused() {
        let error = open("not-gguf", b"GGML and then some more bytes").unwrap_err();
        assert!(matches!(error, GgufError::NotGguf(_)), "{error}");
        assert!(error.to_string().contains("GGML"));

        let missing = std::env::temp_dir().join("llisp-gguf-no-such-file.gguf");
        assert!(matches!(Gguf::open(missing), Err(GgufError::Io(_))));

        let invalid = |test: &str, file: Bytes| {
            let error = open(test, &file.0).unwrap_err();
            assert!(matches!(error, GgufError::Invalid(_)), "{test}: {error}");
        };
        // Versions 0 and 1, a newer one, and a big-endian 3.
        for version in [0u32, 1, 4, 3 << 24] {
            let file = Bytes::default().raw(b"GGUF").u32(version).u64(0).u64(0);
            invalid("version", file);
        }
        // Counts below zero.
        invalid("tensor-count", Bytes::header(u64::MAX, 0));
        invalid("pair-count", Bytes::header(0, u64::MAX));
        // A value type GGUF does not have, and an array of arrays.
        invalid("value-type", Bytes::header(0, 1).key("k", 13).u64(0));
        invalid(
            "nested",
            Bytes::header(0, 1).key("k", 9).u32(9).u64(1).u32(0).u64(0),
        );
        // The same key, or the same tensor name, twice.
        invalid(
            "key-twice",
            Bytes::header(0, 2)
                .key("k", 7)
                .raw(&[1])
                .key("k", 7)
                .raw(&[1]),
        );
        let twice = Bytes::header(2, 0)
            .tensor("t", &[1], 0, 0)
            .tensor("t", &[1], 0, 32);
        invalid("name-twice", twice.pad(32).raw(&[0; 64]));
        // A type ggml removed, one it never had, a row that is not whole
        // blocks, five dimensions, and a negative dimension.
        for kind in [4, 31, 44, u32::MAX] {
            let file = Bytes::header(1, 0).tensor("t", &[32], kind, 0);
            invalid("type", file.pad(32).raw(&[0; 64]));
        }
        let ragged = Bytes::header(1, 0).tensor("t", &[48, 2], 42, 0);
        invalid("ragged", ragged.pad(32).raw(&[0; 64]));
        let deep = Bytes::header(1, 0).tensor("t", &[1, 1, 1, 1, 1], 0, 0);
        invalid("dims", deep.pad(32).raw(&[0; 64]));
        let negative = Bytes::header(1, 0).tensor("t", &[u64::MAX], 0, 0);
        invalid("negative", negative.pad(32).raw(&[0; 64]));
        // Dimensions whose product cannot be counted.
        let huge = Bytes::header(1, 0).tensor("t", &[1 << 40, 1 << 40], 0, 0);
        invalid("huge", huge.pad(32).raw(&[0; 64]));
        // A first tensor that does not start at 0.
        let late = Bytes::header(1, 0).tensor("t", &[1], 0, 32);
        invalid("offset", late.pad(32).raw(&[0; 64]));
    }

    #[test]
    fn lengths_that_lie_do_not_allocate() {
        let truncated = |test: &str, file: Bytes| {
            let error = open(test, &file.0).unwrap_err();
            assert!(matches!(error, GgufError::Truncated(_)), "{test}: {error}");
        };
        // More tensors or pairs than the file has bytes for.
        truncated("tensors", Bytes::header(1 << 40, 0));
        truncated("pairs", Bytes::header(0, 1 << 40));
        // A key, a string value and arrays longer than the file.
        truncated("key", Bytes::header(0, 1).u64(1 << 20).raw(b"k"));
        truncated("string", Bytes::header(0, 1).key("k", 8).u64(1 << 29));
        truncated(
            "array",
            Bytes::header(0, 1).key("k", 9).u32(10).u64(1 << 29),
        );
        truncated(
            "strings",
            Bytes::header(0, 1).key("k", 9).u32(8).u64(1 << 29),
        );
        // A tensor larger than the file.
        let large = Bytes::header(1, 0).tensor("t", &[1 << 30, 1 << 20], 0, 0);
        truncated("tensor", large.pad(32).raw(&[0; 64]));
    }

    #[test]
    fn every_type_ggml_has_is_known_once() {
        // 44 numbers, less the 8 ggml removed.
        assert_eq!(GGML_TYPES.len(), 44 - 8);
        for (index, (number, name, block_values, block_bytes)) in GGML_TYPES.iter().enumerate() {
            assert!(*block_values > 0 && *block_bytes > 0, "{name}");
            assert!(
                GGML_TYPES[..index]
                    .iter()
                    .all(|(n, m, ..)| n != number && m != name),
                "{name}"
            );
            assert_eq!(GgmlType::from_number(*number).unwrap().name, *name);
        }
        for removed in [4, 5, 31, 32, 33, 36, 37, 38, 44] {
            assert_eq!(GgmlType::from_number(removed), None);
        }
        // Where a device format exists, the two agree on the name and the
        // block, and no other type claims the format.
        for format in WeightFormat::ALL {
            let kinds: Vec<GgmlType> = GGML_TYPES
                .iter()
                .filter_map(|(number, ..)| GgmlType::from_number(*number))
                .filter(|kind| kind.format() == Some(format))
                .collect();
            assert_eq!(kinds.len(), 1, "{}", format.name());
            assert_eq!(kinds[0].name, format.name());
            assert_eq!(kinds[0].block_values, format.block_values() as u64);
            assert_eq!(kinds[0].block_bytes, format.block_bytes() as u64);
        }
    }
}
