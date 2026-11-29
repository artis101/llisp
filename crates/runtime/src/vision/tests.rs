//! The vision path's checks. The JPEG fixtures were made with ffmpeg's
//! mjpeg encoder and libjpeg's `cjpeg` from synthetic test patterns; their
//! `.rgb8` files are what the reference's stb_image call decodes them to.
//!
//! The parity checks against the reference's recorded embeddings run only
//! where the recordings are: `LLISP_PARITY_DIR` (the recordings) and
//! `LLISP_MMPROJ` (the projector file).

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use super::{
    Image, MAX_TOKENS, Projector, VisionError, decode_jpeg, embed_size, embed_size_within,
    preprocess, resize, tokens_for, tokens_within,
    vit::{erf, gelu_erf},
};

fn fixture(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/vision")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// How many bytes differ, and the largest difference.
fn byte_diff(a: &[u8], b: &[u8]) -> (usize, u8) {
    assert_eq!(a.len(), b.len());
    let mut count = 0;
    let mut max = 0;
    for (&x, &y) in a.iter().zip(b) {
        if x != y {
            count += 1;
            max = max.max(x.abs_diff(y));
        }
    }
    (count, max)
}

#[test]
fn fixtures_decode_as_the_reference_does() {
    let cases = [
        ("c420", 37, 29),
        ("c422", 37, 29),
        ("c444", 37, 29),
        ("gray", 53, 41),
        ("m420", 80, 48),
        ("restart", 53, 41),
        // ffmpeg with slice threads: restart markers between slices.
        ("slices", 96, 64),
    ];
    for (name, width, height) in cases {
        let image =
            decode_jpeg(&fixture(&format!("{name}.jpg"))).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((image.width, image.height), (width, height), "{name}");
        let (count, max) = byte_diff(&image.rgb8, &fixture(&format!("{name}.rgb8")));
        assert_eq!(
            (count, max),
            (0, 0),
            "{name}: bytes differing, largest difference"
        );
    }
}

#[test]
fn progressive_files_are_refused() {
    match decode_jpeg(&fixture("progressive.jpg")) {
        Err(VisionError::Jpeg(why)) => assert!(why.contains("progressive"), "{why}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert!(matches!(
        decode_jpeg(b"\x89PNG\r\n"),
        Err(VisionError::Jpeg(_))
    ));
    assert!(matches!(decode_jpeg(b""), Err(VisionError::Jpeg(_))));
}

#[test]
fn damaged_files_give_errors_not_panics() {
    for name in ["c420.jpg", "restart.jpg", "gray.jpg"] {
        let bytes = fixture(name);
        for len in 0..bytes.len() {
            let _ = decode_jpeg(&bytes[..len]);
        }
        let mut state = 0x2545_f491_u32;
        for _ in 0..2000 {
            let mut damaged = bytes.clone();
            for _ in 0..3 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let at = state as usize % damaged.len();
                damaged[at] = (state >> 8) as u8;
            }
            let _ = decode_jpeg(&damaged);
        }
    }
}

#[test]
fn erf_is_accurate() {
    let known = [
        (0.1, 0.112_462_916_018_284_9),
        (0.5, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (2.0, 0.995_322_265_018_952_7),
        (3.0, 0.999_977_909_503_001_4),
    ];
    for (x, want) in known {
        assert!((erf(x) - want).abs() < 2e-7, "erf({x}) = {}", erf(x));
        assert!((erf(-x) + want).abs() < 2e-7);
    }
    assert_eq!(gelu_erf(0.0), 0.0);
    // 0.5 x (1 + erf(x / sqrt 2)) at x = 1 and -1.
    assert!((gelu_erf(1.0) - 0.841_344_7).abs() < 1e-6);
    assert!((gelu_erf(-1.0) + 0.158_655_3).abs() < 1e-6);
    // Far out the negative side keeps its relative accuracy.
    let want = -5.0 * 0.5 * 5.733_031_437_583_878e-7;
    assert!(((gelu_erf(-5.0) as f64 - want) / want).abs() < 1e-5);
}

#[test]
fn padding_and_normalization_match_the_reference() {
    let (w, h, planes) = preprocess(1, 1, &[0, 255, 128]).unwrap();
    assert_eq!((w, h), (40, 40));
    assert_eq!(planes.len(), 3 * 40 * 40);
    assert_eq!(planes[0], -1.0);
    assert_eq!(planes[1600], 1.0);
    assert_eq!(planes[3200], (128.0 - 127.5) / 127.5);
    let pad = (-1.0f32 - 127.5) / 127.5;
    assert!((pad + 1.007_843_1).abs() < 1e-6);
    assert_eq!(planes[1], pad);
    assert_eq!(planes[40], pad);
    assert!(preprocess(2, 2, &[0; 11]).is_err());
    assert!(preprocess(0, 2, &[]).is_err());
}

#[test]
fn token_counts() {
    assert_eq!(tokens_for(640, 640), 256);
    assert_eq!(tokens_for(640, 480), 192);
    assert_eq!(tokens_for(1280, 720), 576);
    assert_eq!(tokens_for(1000, 700), 450);
    assert_eq!(tokens_for(1, 1), 1);
    assert_eq!(embed_size(2560, 2560), (2560, 2560));
    assert_eq!(embed_size(3000, 3000), (2560, 2560));
    assert_eq!(tokens_for(3000, 3000), 4096);
    assert!(tokens_for(8000, 1000) <= 4096);
    // Over the limit when aligned up, within it when rounded: resized to
    // the rounded size.
    assert_eq!(embed_size(2561, 2560), (2560, 2560));
}

#[test]
fn token_counts_under_a_lower_limit() {
    // A camera frame at a half and a quarter of its rows.
    assert_eq!(embed_size_within(1280, 720, 288), (880, 480));
    assert_eq!(tokens_within(1280, 720, 288), 264);
    assert_eq!(embed_size_within(1280, 720, 144), (640, 360));
    assert_eq!(tokens_within(1280, 720, 144), 144);
    // Within the limit: as it is.
    assert_eq!(embed_size_within(640, 480, 192), (640, 480));
    assert_eq!(tokens_within(1280, 720, MAX_TOKENS), tokens_for(1280, 720));
    assert_eq!(tokens_within(1280, 720, 1), 1);
}

#[test]
fn bicubic_keeps_flat_images_flat() {
    let src: Vec<u8> = [10u8, 200, 77].repeat(50 * 30);
    let out = resize::bicubic(50, 30, &src, 20, 13);
    assert_eq!(out, [10u8, 200, 77].repeat(20 * 13));
    let out = resize::bicubic(50, 30, &src, 50, 7);
    assert_eq!(out.len(), 50 * 7 * 3);
}

/// Statistics of `ours` against `want`, both `rows x width`.
struct Agreement {
    max_abs: f32,
    rms_ref: f64,
    rms_err: f64,
    worst_cos: f64,
    worst_row: usize,
    worst_row_rel: f64,
}

fn agreement(ours: &[f32], want: &[f32], width: usize) -> Agreement {
    assert_eq!(ours.len(), want.len());
    let mut max_abs = 0.0f32;
    let (mut ss_ref, mut ss_err) = (0.0f64, 0.0f64);
    let (mut worst_cos, mut worst_row, mut worst_row_rel) = (1.0f64, 0, 0.0f64);
    for (row, (a, b)) in ours.chunks(width).zip(want.chunks(width)).enumerate() {
        let (mut dot, mut aa, mut bb, mut ee) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            max_abs = max_abs.max((x - y).abs());
            let (x, y) = (f64::from(x), f64::from(y));
            dot += x * y;
            aa += x * x;
            bb += y * y;
            ee += (x - y) * (x - y);
        }
        ss_ref += bb;
        ss_err += ee;
        let cos = dot / (aa.sqrt() * bb.sqrt()).max(1e-30);
        let rel = (ee / bb.max(1e-30)).sqrt();
        if cos < worst_cos {
            worst_cos = cos;
            worst_row = row;
        }
        worst_row_rel = worst_row_rel.max(rel);
    }
    let count = ours.len() as f64;
    Agreement {
        max_abs,
        rms_ref: (ss_ref / count).sqrt(),
        rms_err: (ss_err / count).sqrt(),
        worst_cos,
        worst_row,
        worst_row_rel,
    }
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

const SIZES: [(usize, usize); 2] = [(640, 480), (1280, 720)];

/// The reference's own decodes of the parity images.
#[test]
fn parity_images_decode_byte_for_byte() {
    let Some(dir) = env_path("LLISP_PARITY_DIR") else {
        println!("skipped: LLISP_PARITY_DIR not set");
        return;
    };
    for (w, h) in SIZES {
        let jpeg = std::fs::read(dir.join(format!("model/images/test-{w}x{h}.jpg"))).unwrap();
        let start = Instant::now();
        let Image {
            width,
            height,
            rgb8,
        } = decode_jpeg(&jpeg).unwrap();
        let took = start.elapsed();
        assert_eq!((width, height), (w, h));
        for want in [
            dir.join(format!("model/vision/{w}x{h}/image.rgb8")),
            dir.join(format!("model/images/test-{w}x{h}.rgb8")),
        ] {
            let want = std::fs::read(&want).unwrap();
            let (count, max) = byte_diff(&rgb8, &want);
            println!(
                "{w}x{h}: decoded in {took:.2?}; {count} of {} bytes differ, largest by {max}",
                want.len()
            );
            assert_eq!(count, 0);
        }
    }
}

/// The projector against the reference's recorded embeddings (which ran
/// on Metal, F16 in places, so not to the bit).
#[test]
fn parity_with_the_reference_projector() {
    let (Some(dir), Some(mmproj)) = (env_path("LLISP_PARITY_DIR"), env_path("LLISP_MMPROJ")) else {
        println!("skipped: LLISP_PARITY_DIR or LLISP_MMPROJ not set");
        return;
    };
    let start = Instant::now();
    let projector = Projector::open(&mmproj).unwrap();
    println!(
        "loaded in {:.2?}, on the device: {}",
        start.elapsed(),
        projector.on_device()
    );
    for (w, h) in SIZES {
        let case = dir.join(format!("model/vision/{w}x{h}"));
        let rgb8 = std::fs::read(case.join("image.rgb8")).unwrap();
        let want = read_f32(&case.join("embd.0.bin"));
        let start = Instant::now();
        let ours = projector.embed_rgb(w, h, &rgb8).unwrap();
        let took = start.elapsed();
        assert_eq!(ours.rows, tokens_for(w, h));
        assert_eq!(ours.width, 2304);
        assert_eq!(ours.data.len(), want.len());
        let a = agreement(&ours.data, &want, ours.width);
        println!(
            "{w}x{h} from the reference's pixels: {} rows in {took:.2?}; max abs {:.3e}, rms err {:.3e} / rms ref {:.3e} = {:.3e}; worst row {} cos {:.6}, worst row rel err {:.3e}",
            ours.rows,
            a.max_abs,
            a.rms_err,
            a.rms_ref,
            a.rms_err / a.rms_ref,
            a.worst_row,
            a.worst_cos,
            a.worst_row_rel,
        );
        assert!(
            a.rms_err / a.rms_ref < 5e-3,
            "{w}x{h}: relative error too large"
        );
        assert!(
            a.worst_cos > 0.9995,
            "{w}x{h}: row {} disagrees",
            a.worst_row
        );

        let jpeg = std::fs::read(dir.join(format!("model/images/test-{w}x{h}.jpg"))).unwrap();
        let start = Instant::now();
        let end_to_end = projector.embed_jpeg(&jpeg).unwrap();
        let took = start.elapsed();
        let b = agreement(&end_to_end.data, &want, ours.width);
        println!(
            "{w}x{h} from the JPEG file: {took:.2?}; max abs {:.3e}, rms err / rms ref {:.3e}; identical to the run above: {}",
            b.max_abs,
            b.rms_err / b.rms_ref,
            end_to_end == ours
        );
    }
}

/// The images the device path is checked on: small generated ones, and
/// the recordings' pixels where `LLISP_PARITY_DIR` is.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn device_images() -> Vec<(usize, usize, Vec<u8>)> {
    let (w, h) = (210, 130);
    let rgb8 = (0..w * h * 3)
        .map(|i| {
            let (x, y, c) = (i / 3 % w, i / 3 / w, i % 3);
            ((x * 7 + y * 13 + c * 61 + (x * y) % 37) % 256) as u8
        })
        .collect();
    // One pixel: 4 patches, a single output row.
    let mut images = vec![(w, h, rgb8), (1, 1, vec![200, 30, 90])];
    if let Some(dir) = env_path("LLISP_PARITY_DIR") {
        for (w, h) in SIZES {
            let path = dir.join(format!("model/vision/{w}x{h}/image.rgb8"));
            images.push((w, h, std::fs::read(path).unwrap()));
        }
    }
    images
}

/// The device path against the processor's on the same pixels: the
/// largest difference over the RMS of the processor's rows. Also: the
/// device's rows do not depend on how many queries go to a block of
/// attention; and the time of each, after a warm-up run, with the time of
/// each kind of step when each runs on its own. Run with
/// `--test-threads=1` for the times to mean anything.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn the_device_agrees_with_the_processor() {
    let Some(mmproj) = env_path("LLISP_MMPROJ") else {
        println!("skipped: LLISP_MMPROJ not set");
        return;
    };
    let images = device_images();
    // The processor's rows first, and its 1.3 GB of weights let go
    // before the device's are loaded.
    let want: Vec<_> = {
        let cpu = Projector::load_cpu(&mmproj).unwrap();
        assert!(!cpu.on_device());
        images
            .iter()
            .map(|(w, h, rgb8)| {
                let start = Instant::now();
                let rows = cpu.embed_rgb(*w, *h, rgb8).unwrap();
                println!("{w}x{h}: the processor took {:.2?}", start.elapsed());
                rows
            })
            .collect()
    };
    let start = Instant::now();
    let projector = Projector::open(&mmproj).unwrap();
    println!("device path loaded in {:.2?}", start.elapsed());
    let device = projector.device().expect("this Mac has a Metal device");
    for ((w, h, rgb8), want) in images.iter().zip(&want) {
        let (w, h) = (*w, *h);
        let warm = projector.embed_rgb(w, h, rgb8).unwrap();
        let start = Instant::now();
        let got = projector.embed_rgb(w, h, rgb8).unwrap();
        let took = start.elapsed();
        assert_eq!(got, warm, "{w}x{h}: two runs differ");
        assert_eq!((got.rows, got.width), (want.rows, want.width));
        let a = agreement(&got.data, &want.data, got.width);
        let ratio = f64::from(a.max_abs) / a.rms_ref;
        println!(
            "{w}x{h}: {} rows in {took:.2?} on the device; max abs diff {:.3e} / rms {:.3e} = {ratio:.3e}; rms err / rms {:.3e}; worst row {} cos {:.9}",
            got.rows,
            a.max_abs,
            a.rms_ref,
            a.rms_err / a.rms_ref,
            a.worst_row,
            a.worst_cos,
        );
        assert!(ratio < 5e-4, "{w}x{h}: the device disagrees");

        let (pw, ph, planes) = preprocess(w, h, rgb8).unwrap();
        let mut profile = Vec::new();
        let start = Instant::now();
        let profiled = device
            .embed(&projector.hp, pw, ph, &planes, Some(&mut profile))
            .unwrap();
        println!("{w}x{h}: a batch per step, {:.2?} in all:", start.elapsed());
        for (step, took) in &profile {
            println!("    {step:<20} {took:>10.2?}");
        }
        assert_eq!(profiled, got, "{w}x{h}: a batch per step differs");
        // Two blocks of queries, the last a partial one, for the smallest.
        let budget = 64 * projector.hp.n_head * (pw / 20 * (ph / 20) + 1).div_ceil(32) * 32;
        let blocked = device
            .embed_with(&projector.hp, pw, ph, &planes, budget, None)
            .unwrap();
        assert_eq!(blocked, got, "{w}x{h}: blocks of 64 queries differ");
    }
}
