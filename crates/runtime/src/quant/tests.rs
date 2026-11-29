//! The decoders against ggml.
//!
//! Ground truth comes from a small C++ tool linked against the reference
//! build's `libggml-base`: it parses a GGUF header with
//! `gguf_init_from_file` (no allocation), reads tensor bytes straight from
//! the file with `pread`, and runs `ggml_get_type_traits(type)->to_float`
//! on them (F32 has no `to_float`; its bytes are the values). It writes
//! records of raw block bytes and the f32 ggml made of them:
//!
//! ```text
//! u32 magic "QFX1"   u32 file (0 synthetic, 1 model, 2 projector)
//! u32 ggml type      u32 name length, name
//! u64 ne[4]          u64 first block, u64 block count
//! i64 expert, i64 row (-1, or the expert and row a run of whole rows starts at)
//! raw bytes          f32 values
//! ```
//!
//! Synthetic records are blocks of random bytes, redrawn until they decode
//! to finite values: they reach every table index and scale code. Model
//! records are runs from the start, middle and end of tensors, and whole
//! rows inside experts, addressed with ggml's own `nb[]` strides.
//!
//! A small set is committed under `tests/fixtures/formats/` and runs
//! everywhere. The full set, and the checks that read the model file, run
//! when `LLISP_PARITY_DIR` (and `LLISP_MODEL`) are set.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::tables::*;
use super::*;
use crate::gguf::{GgmlType, Gguf};

struct Record {
    file: u32,
    format: Format,
    name: String,
    ne: [u64; 4],
    first_block: u64,
    expert: i64,
    row: i64,
    raw: Vec<u8>,
    /// The bits of ggml's f32s.
    expected: Vec<u32>,
}

impl Record {
    fn cols(&self) -> usize {
        self.ne[0] as usize
    }

    fn rows(&self) -> usize {
        self.ne[1] as usize
    }
}

/// A cursor over the fixture file.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (part, rest) = self.0.split_at(n);
        self.0 = rest;
        part
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
}

fn records(bytes: &[u8]) -> Vec<Record> {
    let mut r = Reader(bytes);
    let mut out = Vec::new();
    while !r.0.is_empty() {
        assert_eq!(r.take(4), b"QFX1", "record {} has no magic", out.len());
        let file = r.u32();
        let kind = r.u32();
        let name_len = r.u32() as usize;
        let name = String::from_utf8(r.take(name_len).to_vec()).unwrap();
        let ne = [r.u64(), r.u64(), r.u64(), r.u64()];
        let first_block = r.u64();
        let n_blocks = r.u64() as usize;
        let expert = r.u64() as i64;
        let row = r.u64() as i64;
        let format = Format::from_ggml(kind)
            .unwrap_or_else(|| panic!("{name}: no decoder for ggml type {kind}"));
        let raw = r.take(n_blocks * format.block_bytes()).to_vec();
        let expected = r
            .take(n_blocks * format.block_values() * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        out.push(Record {
            file,
            format,
            name,
            ne,
            first_block,
            expert,
            row,
            raw,
            expected,
        });
    }
    out
}

fn committed() -> Vec<Record> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/formats/blocks.bin");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    records(&bytes)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn decode(format: Format, raw: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0; raw.len() / format.block_bytes() * format.block_values()];
    dequantize_blocks(format, raw, &mut out);
    out
}

/// How many values differ in their bits, and the largest difference.
fn differences(got: &[f32], expected: &[u32]) -> (usize, f32) {
    assert_eq!(got.len(), expected.len());
    let mut count = 0;
    let mut worst = 0.0f32;
    for (g, &e) in got.iter().zip(expected) {
        if g.to_bits() != e {
            count += 1;
            worst = worst.max((g - f32::from_bits(e)).abs());
        }
    }
    (count, worst)
}

/// Checks every record bit for bit and returns values compared by format.
fn check(records: &[Record]) -> BTreeMap<&'static str, (usize, usize)> {
    let mut seen: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    for record in records {
        let format = record.format;
        let got = decode(format, &record.raw);
        let (wrong, worst) = differences(&got, &record.expected);
        assert_eq!(
            wrong,
            0,
            "{} ({}) from block {}: {wrong} of {} values differ from ggml, by up to {worst:e}",
            record.name,
            format.name(),
            record.first_block,
            got.len()
        );
        if record.expert >= 0 {
            // Whole rows of one expert: the tool found them with ggml's
            // strides, and the helpers here must land on the same bytes.
            let (cols, rows) = (record.cols(), record.rows());
            let (expert, row) = (record.expert as usize, record.row as usize);
            assert_eq!(
                format.expert_row_offset(cols, rows, expert, row),
                record.first_block * format.block_bytes() as u64,
                "{}: expert {expert} row {row}",
                record.name
            );
            let n_rows = record.raw.len() / format.row_bytes(cols);
            let mut out = vec![0.0; cols];
            for i in 0..n_rows {
                dequantize_row(format, &record.raw, cols, i, &mut out);
                assert_eq!(bits(&out), record.expected[i * cols..(i + 1) * cols]);
            }
        }
        let entry = seen.entry(format.name()).or_default();
        entry.0 += 1;
        entry.1 += got.len();
    }
    seen
}

fn report(what: &str, seen: &BTreeMap<&'static str, (usize, usize)>) {
    for (name, (records, values)) in seen {
        println!("{what}: {name:8} {records:4} records, {values:9} values, all bit-exact");
    }
}

fn env_path(name: &str) -> Option<PathBuf> {
    let value = std::env::var_os(name).filter(|v| !v.is_empty());
    if value.is_none() {
        println!("skipped: {name} not set");
    }
    value.map(PathBuf::from)
}

fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[test]
fn blocks_match_the_ggml_type_table() {
    for format in Format::ALL {
        let kind = GgmlType::from_number(format.ggml_type()).unwrap();
        assert_eq!(kind.name, format.name());
        assert_eq!(kind.block_values, format.block_values() as u64, "{kind:?}");
        assert_eq!(kind.block_bytes, format.block_bytes() as u64, "{kind:?}");
        assert_eq!(Format::from_ggml(kind.number), Some(format));
        assert!(format.block_values() <= MAX_BLOCK_VALUES);
    }
    // Types ggml has and this module does not decode.
    for number in [3, 10, 11, 15, 20, 21, 29, 41, 43, 99] {
        assert_eq!(Format::from_ggml(number), None);
    }
}

#[test]
fn tables_are_the_generated_ones() {
    let u64s = |t: &[u64]| fnv(t.iter().flat_map(|v| v.to_le_bytes()));
    assert_eq!(fnv(KMASK_IQ2XS), KMASK_IQ2XS_FNV);
    assert_eq!(fnv(KSIGNS_IQ2XS), KSIGNS_IQ2XS_FNV);
    assert_eq!(u64s(&IQ2XXS_GRID), IQ2XXS_GRID_FNV);
    assert_eq!(u64s(&IQ2XS_GRID), IQ2XS_GRID_FNV);
    assert_eq!(u64s(&IQ2S_GRID), IQ2S_GRID_FNV);
    assert_eq!(
        fnv(IQ3XXS_GRID.iter().flat_map(|v| v.to_le_bytes())),
        IQ3XXS_GRID_FNV
    );
    assert_eq!(fnv(KVALUES_IQ4NL.map(|v| v as u8)), KVALUES_IQ4NL_FNV);
    assert_eq!(fnv(KVALUES_FP4.map(|v| v as u8)), KVALUES_FP4_FNV);
    assert_eq!(u64s(&IQ1S_GRID), IQ1S_GRID_FNV);
}

#[test]
fn tables_have_the_shape_the_decoders_assume() {
    for (j, mask) in KMASK_IQ2XS.into_iter().enumerate() {
        assert_eq!(mask, 1 << j);
    }
    for (i, signs) in KSIGNS_IQ2XS.into_iter().enumerate() {
        let parity = (i.count_ones() % 2) as u8;
        assert_eq!(signs, i as u8 | (parity << 7));
    }
    let magnitudes = |grid: &[u64], allowed: &[u8]| {
        grid.iter()
            .flat_map(|entry| entry.to_le_bytes())
            .all(|byte| allowed.contains(&byte))
    };
    assert!(magnitudes(&IQ2XXS_GRID, &[8, 25, 43]));
    assert!(magnitudes(&IQ2XS_GRID, &[8, 25, 43]));
    assert!(magnitudes(&IQ2S_GRID, &[8, 25, 43]));
    assert!(magnitudes(&IQ1S_GRID, &[0xff, 0, 1]));
    assert!(
        IQ3XXS_GRID
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .all(|byte| [4, 12, 20, 28, 36, 44, 52, 62].contains(&byte))
    );
    assert_eq!(IQ2XXS_GRID[1], 0x0808_0808_0808_082b);
    assert_eq!(IQ1S_GRID[1], 0xffff_ffff_ffff_ff01);
    assert_eq!(IQ3XXS_GRID[1], 0x0404_0414);
}

#[test]
fn committed_fixtures_decode_bit_for_bit() {
    let records = committed();
    let seen = check(&records);
    report("committed", &seen);
    // Every format has ground truth, and every format the model file holds
    // has blocks from the model, not only synthetic ones.
    for format in Format::ALL {
        assert!(
            seen.contains_key(format.name()),
            "no fixture for {format:?}"
        );
        let from_model = records.iter().any(|r| r.format == format && r.file == 1);
        let in_model = !matches!(format, Format::F16 | Format::Q4_0);
        assert_eq!(from_model, in_model, "{format:?}");
    }
    // The seven expert-tensor formats each have a row from inside an expert.
    let experts: Vec<&str> = records
        .iter()
        .filter(|r| r.expert == 57)
        .map(|r| r.format.name())
        .collect();
    assert_eq!(
        experts,
        [
            "iq2_xxs", "iq2_xs", "iq1_s", "iq2_s", "mxfp4", "nvfp4", "q2_0"
        ]
    );
}

#[test]
fn dot_row_is_the_plain_loop() {
    for record in committed() {
        let format = record.format;
        // Treat the record's blocks as a matrix of one-block rows, and as
        // one long row.
        for cols in [format.block_values(), record.expected.len()] {
            let rows = record.expected.len() / cols;
            let x: Vec<f32> = (0..cols)
                .map(|c| ((c * 37 + 11) % 64) as f32 / 16.0 - 2.0)
                .collect();
            for row in 0..rows {
                let weights = &record.expected[row * cols..(row + 1) * cols];
                let mut sum32 = 0.0f32;
                let mut sum64 = 0.0f64;
                for (&w, &x) in weights.iter().zip(&x) {
                    let w = f32::from_bits(w);
                    sum32 += w * x;
                    sum64 += f64::from(w) * f64::from(x);
                }
                let got32 = dot_row(format, &record.raw, cols, row, &x);
                let got64 = dot_row_f64(format, &record.raw, cols, row, &x);
                assert_eq!(got32.to_bits(), sum32.to_bits(), "{}", record.name);
                assert_eq!(got64.to_bits(), sum64.to_bits(), "{}", record.name);
            }
        }
    }
}

#[test]
fn rows_and_experts_are_found_by_stride() {
    // Three experts of two rows of two Q8_0 blocks, every block's values
    // equal to its number.
    let format = Format::Q8_0;
    let (cols, rows, experts) = (64, 2, 3);
    let mut tensor = Vec::new();
    for block in 0..experts * rows * 2 {
        tensor.extend_from_slice(&0x3c00u16.to_le_bytes());
        tensor.extend_from_slice(&[block as u8; 32]);
    }
    assert_eq!(format.row_bytes(cols), 68);
    assert_eq!(format.expert_bytes(cols, rows), 136);
    assert_eq!(tensor.len(), experts * format.expert_bytes(cols, rows));
    let mut out = vec![0.0; cols];
    for expert in 0..experts {
        let matrix = format.expert(&tensor, cols, rows, expert);
        for row in 0..rows {
            let first = ((expert * rows + row) * 2) as f32;
            dequantize_row(format, matrix, cols, row, &mut out);
            assert!(out[..32].iter().all(|&v| v == first));
            assert!(out[32..].iter().all(|&v| v == first + 1.0));
            let offset = format.expert_row_offset(cols, rows, expert, row) as usize;
            assert_eq!(offset, (expert * rows + row) * 68);
            assert_eq!(
                dot_row(format, matrix, cols, row, &vec![1.0; cols]),
                64.0 * first + 32.0
            );
        }
    }
    // The model's own strides (formats with 128 experts of 2304 rows).
    assert_eq!(Format::Iq1S.row_bytes(2304), 450);
    assert_eq!(Format::Iq2S.expert_bytes(2304, 2304), 1_700_352);
    assert_eq!(Format::Mxfp4.row_bytes(1152), 612);
    assert_eq!(
        Format::Nvfp4.expert_row_offset(1152, 2304, 127, 2303),
        191_102_976 - 648
    );
}

#[test]
#[should_panic(expected = "whole blocks of 256 values")]
fn a_row_that_is_not_whole_blocks_is_refused() {
    Format::Q4K.row_bytes(1152);
}

#[test]
#[should_panic(expected = "whole 34-byte blocks")]
fn a_partial_block_is_refused() {
    dequantize_blocks(Format::Q8_0, &[0; 35], &mut [0.0; 32]);
}

#[test]
#[should_panic(expected = "do not decode to 31 values")]
fn an_output_of_the_wrong_length_is_refused() {
    dequantize_blocks(Format::Q8_0, &[0; 34], &mut [0.0; 31]);
}

/// The full fixture set on the machine that has it.
#[test]
fn full_fixtures_decode_bit_for_bit() {
    let Some(dir) = env_path("LLISP_PARITY_DIR") else {
        return;
    };
    let path = dir.join("formats/blocks.bin");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let records = records(&bytes);
    let seen = check(&records);
    report("full", &seen);
    assert_eq!(seen.len(), Format::ALL.len());

    // With the files at hand, read the same ranges through this crate's
    // own reader and addressing, and expect the same bytes and values.
    let files = [(1, env_path("LLISP_MODEL")), (2, env_path("LLISP_MMPROJ"))];
    for (tag, path) in files {
        let Some(path) = path else { continue };
        let gguf = Gguf::open(&path).unwrap();
        let mut reread = 0;
        for record in records.iter().filter(|r| r.file == tag) {
            let format = record.format;
            let tensor = gguf.tensor(&record.name).unwrap();
            assert_eq!(Format::from_ggml(tensor.kind.number), Some(format));
            for (axis, &ne) in record.ne.iter().enumerate() {
                assert_eq!(tensor.dim(axis), ne, "{}", record.name);
            }
            if record.expert < 0 {
                let mut raw = vec![0; record.raw.len()];
                let offset = record.first_block * format.block_bytes() as u64;
                gguf.read_at(tensor, offset, &mut raw).unwrap();
                assert_eq!(raw, record.raw, "{}", record.name);
            } else {
                let (cols, rows) = (record.cols(), record.rows());
                let (expert, row) = (record.expert as usize, record.row as usize);
                let mut matrix = vec![0; format.expert_bytes(cols, rows)];
                let offset = format.expert_row_offset(cols, rows, expert, 0);
                gguf.read_at(tensor, offset, &mut matrix).unwrap();
                let mut out = vec![0.0; cols];
                for i in 0..record.raw.len() / format.row_bytes(cols) {
                    dequantize_row(format, &matrix, cols, row + i, &mut out);
                    assert_eq!(
                        bits(&out),
                        record.expected[i * cols..(i + 1) * cols],
                        "{} expert {expert} row {}",
                        record.name,
                        row + i
                    );
                }
            }
            reread += 1;
        }
        println!("file {tag}: {reread} records read again from the file and matched");
    }
}

/// Whole tensors, every element, and the type list of the files.
#[test]
fn whole_tensors_decode_bit_for_bit() {
    let (Some(dir), Some(model)) = (env_path("LLISP_PARITY_DIR"), env_path("LLISP_MODEL")) else {
        return;
    };
    let gguf = Gguf::open(&model).unwrap();

    // Every tensor in the file has a decoder, and its size is its blocks.
    let mut present: BTreeMap<u32, usize> = BTreeMap::new();
    for tensor in &gguf.tensors {
        let format = Format::from_ggml(tensor.kind.number)
            .unwrap_or_else(|| panic!("{}: no decoder for {}", tensor.name, tensor.kind.name));
        let blocks = tensor.elements() / format.block_values() as u64;
        assert_eq!(blocks * format.block_bytes() as u64, tensor.bytes);
        assert!(tensor.dim(0).is_multiple_of(format.block_values() as u64));
        *present.entry(tensor.kind.number).or_default() += 1;
    }
    println!("types in the model file: {present:?}");
    assert_eq!(
        present.keys().copied().collect::<Vec<_>>(),
        [0, 8, 12, 13, 14, 16, 17, 18, 19, 22, 23, 30, 39, 40, 42]
    );
    if let Some(mmproj) = env_path("LLISP_MMPROJ") {
        let gguf = Gguf::open(&mmproj).unwrap();
        for tensor in &gguf.tensors {
            assert!(matches!(tensor.kind.number, 0 | 8), "{}", tensor.name);
        }
    }

    let names = [
        "blk.0.attn_q_clip.weight",
        "blk.0.attn_rel_bias.weight",
        "blk.5.attn_k_conv_proj.weight",
        "blk.0.attn_sink_proj.weight",
        "blk.6.loop_q_ctrl_down.weight",
        "blk.6.loop_ffn_ctrl_gain.weight",
        "blk.0.attn_rel.weight",
        "blk.20.attn_q.weight",
        "blk.23.attn_rel.weight",
        "blk.21.attn_v.weight",
        "blk.15.attn_k.weight",
    ];
    for name in names {
        let tensor = gguf.tensor(name).unwrap();
        let format = Format::from_ggml(tensor.kind.number).unwrap();
        let raw = gguf.read(tensor).unwrap();
        let path = dir.join(format!("formats/tensors/{name}.f32"));
        let expected = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let expected: Vec<u32> = expected
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(expected.len() as u64, tensor.elements(), "{name}");
        let got = decode(format, &raw);
        let (wrong, worst) = differences(&got, &expected);
        assert_eq!(
            wrong, 0,
            "{name}: {wrong} values differ, by up to {worst:e}"
        );

        // The same values again, a row at a time.
        let cols = tensor.dim(0) as usize;
        let rows = got.len() / cols;
        let mut out = vec![0.0; cols];
        for row in 0..rows {
            dequantize_row(format, &raw, cols, row, &mut out);
            assert_eq!(
                bits(&out),
                expected[row * cols..(row + 1) * cols],
                "{name} row {row}"
            );
        }
        println!(
            "{name}: {} [{cols} x {rows}], {} values, all bit-exact",
            format.name(),
            got.len()
        );
    }
}
