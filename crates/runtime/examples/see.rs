//! Times the projector on raw pixels, alone and beside the loaded model.
//!
//! usage: see <mmproj.gguf> <image.rgb8> <width> <height> [model.gguf]

use std::{fs, time::Instant};

use llisp_runtime::{model::Model, vision::Projector};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: see <mmproj.gguf> <image.rgb8> <width> <height> [model.gguf]");
        std::process::exit(2);
    }
    let pixels = fs::read(&args[2]).expect("the image");
    let (width, height): (usize, usize) = (
        args[3].parse().expect("a width"),
        args[4].parse().expect("a height"),
    );
    let model = args
        .get(5)
        .map(|path| Model::open(path).expect("the model loads"));
    let projector = Projector::open(&args[1]).expect("the projector loads");
    for _ in 0..4 {
        let started = Instant::now();
        let rows = projector
            .embed_rgb(width, height, &pixels)
            .expect("the image embeds");
        println!(
            "{} rows in {:.2} s{}",
            rows.rows,
            started.elapsed().as_secs_f32(),
            if model.is_some() {
                ", beside the model"
            } else {
                ""
            }
        );
    }
}
