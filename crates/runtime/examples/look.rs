//! Asks the model about an image through the engine, as a camera question
//! is asked: the real chat format, greedy, the default reasoning effort.
//! Prints the answer, how many positions the image became, and where the
//! time went. For weighing `LLISP_IMAGE_EXPERTS` and `LLISP_IMAGE_TOKENS`
//! against the answers they give.
//!
//! usage:
//!   look <model.gguf> <mmproj.gguf> <image.jpg> <question> [max tokens]
//!   look <model.gguf> <mmproj.gguf> --jobs <jobs.tsv> [max tokens]
//!   look <model.gguf> <mmproj.gguf> --hidden <image.jpg> <out.bin>
//!
//! The image's file name, less `.jpg`, is its media id: letters, digits,
//! `-` and `_`. A jobs file has a line per question, `name<TAB>image<TAB>
//! question`, all asked in one load; each job prints one JSON line.
//!
//! `--hidden` evaluates a short prompt of text and the image's first rows
//! with the model alone and writes the last position's hidden state and
//! scores to `out.bin`, for comparing the device with the processor
//! (`LLISP_CPU`). The embeddings are kept in `out.bin.embd` and reused, so
//! that both runs read the same ones. With `LOOK_ONE` set the positions go
//! one at a time.

use std::{
    fs,
    io::Write,
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

use llisp_core::{MediaHandle, MediaKind};
use llisp_engine::{Engine, GenerateRequest, ModelRef, Output, Role, Sampling, Segment};
use llisp_runtime::{
    EdgeRuntime, Embedder,
    model::{Input, Model, State},
    tokenizer::Tokenizer,
    vision::Projector,
};
use serde_json::json;

/// The projector, timing each image it embeds.
struct Timed {
    projector: Projector,
    /// (rows, seconds) of the last image.
    last: Arc<Mutex<Option<(usize, f32)>>>,
}

impl Embedder for Timed {
    fn embed_jpeg(&self, jpeg: &[u8]) -> Result<Vec<f32>, String> {
        let started = Instant::now();
        let rows = self.projector.embed_jpeg(jpeg).map_err(|e| e.to_string())?;
        *self.last.lock().expect("not poisoned") =
            Some((rows.rows, started.elapsed().as_secs_f32()));
        Ok(rows.data)
    }
}

const SYSTEM: &str = "You are a helpful assistant. Answer briefly.";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!(
            "usage: look <model.gguf> <mmproj.gguf> <image.jpg> <question> [max tokens]\n       \
             look <model.gguf> <mmproj.gguf> --jobs <jobs.tsv> [max tokens]\n       \
             look <model.gguf> <mmproj.gguf> --hidden <image.jpg> <out.bin>"
        );
        std::process::exit(2);
    }
    if args[3] == "--hidden" {
        hidden(
            &args[1],
            &args[2],
            &args[4],
            args.get(5).expect("an output file"),
        );
        return;
    }
    let max_tokens: u32 = args.get(5).and_then(|n| n.parse().ok()).unwrap_or(4096);
    let jobs: Vec<(String, String, String)> = if args[3] == "--jobs" {
        fs::read_to_string(&args[4])
            .expect("the jobs file")
            .lines()
            .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
            .map(|line| {
                let mut fields = line.splitn(3, '\t');
                let mut next = || fields.next().expect("name, image, question").to_string();
                (next(), next(), next())
            })
            .collect()
    } else {
        vec![("one".into(), args[3].clone(), args[4].clone())]
    };

    let last = Arc::new(Mutex::new(None));
    let max_rows = Arc::new(Mutex::new(0));
    let mut engine = EdgeRuntime::new().with_projector({
        let (last, max_rows) = (Arc::clone(&last), Arc::clone(&max_rows));
        move |path| {
            let projector = Projector::open(path).map_err(|e| e.to_string())?;
            *max_rows.lock().expect("not poisoned") = projector.max_tokens();
            Ok(Box::new(Timed {
                projector,
                last: Arc::clone(&last),
            }) as Box<dyn Embedder>)
        }
    });
    let started = Instant::now();
    engine
        .load(&ModelRef {
            name: "inkling-2-mini".to_string(),
            path: Some(args[1].clone().into()),
            projector: Some(args[2].clone().into()),
        })
        .expect("the model loads");
    let model = engine.model().expect("loaded");
    let (experts, image_experts) = (model.experts_for(false), model.experts_for(true));
    let max_rows = *max_rows.lock().expect("not poisoned");
    eprintln!(
        "loaded in {:.1} s: text positions choose {experts} experts, image positions \
         {image_experts}; an image gives at most {max_rows} positions",
        started.elapsed().as_secs_f32()
    );

    for (name, image, question) in jobs {
        let path = Path::new(&image);
        let id = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .expect("an image file name")
            .to_string();
        let dir = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        engine = engine.with_media_dir(dir);
        let mut user = Segment::new(Role::User, question.clone());
        user.media.push(MediaHandle {
            id,
            kind: MediaKind::Image,
        });
        let context = [Segment::new(Role::Prefix, SYSTEM), user];
        eprintln!("job: {name}");
        *last.lock().expect("not poisoned") = None;

        // The prompt first, alone, so its time is its own; the turn then
        // finds it already evaluated.
        let started = Instant::now();
        engine
            .prefix_cache()
            .expect("the engine keeps prefixes")
            .save(&name, &context)
            .expect("the prompt is evaluated");
        let prompt = started.elapsed().as_secs_f32();
        let (rows, projector) = last.lock().expect("not poisoned").unwrap_or((0, 0.0));

        let started = Instant::now();
        let turn = engine
            .generate(
                &GenerateRequest {
                    context: &context,
                    sampling: Sampling::default(),
                    max_tokens,
                    grammar: None,
                },
                &mut |_| {},
            )
            .expect("a turn");
        let generation = started.elapsed().as_secs_f32();
        let answer = match turn.output {
            Output::Text(text) => text,
            Output::Call(call) => serde_json::to_string(&call).unwrap_or_default(),
        };
        let line = json!({
            "name": name,
            "image": image,
            "question": question,
            "image_experts": image_experts,
            "max_rows": max_rows,
            "rows": rows,
            "projector_s": projector,
            "prompt_s": prompt - projector,
            "generation_s": generation,
            "total_s": prompt + generation,
            "tokens_in": turn.tokens_in,
            "tokens_out": turn.tokens_out,
            "hit_limit": turn.tokens_out >= max_tokens,
            "answer": answer,
        });
        println!("{line}");
        let _ = std::io::stdout().flush();
    }
}

/// The hidden state and scores after a short prompt with the image's first
/// rows in it, written to `out`.
fn hidden(model_path: &str, mmproj: &str, image: &str, out: &str) {
    let model = Model::open(model_path).expect("the model loads");
    let e = model.hp.n_embd;
    let embd_path = format!("{out}.embd");
    let embd: Vec<f32> = match fs::read(&embd_path) {
        Ok(bytes) => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Err(_) => {
            let projector = Projector::open(mmproj).expect("the projector loads");
            let rows = projector
                .embed_jpeg(&fs::read(image).expect("the image"))
                .expect("the image embeds");
            let keep = &rows.data[..rows.width * rows.rows.min(24)];
            let bytes: Vec<u8> = keep.iter().flat_map(|v| v.to_le_bytes()).collect();
            fs::write(&embd_path, bytes).expect("the embeddings are written");
            keep.to_vec()
        }
    };
    let tokenizer = Tokenizer::open(model_path).expect("the tokenizer loads");
    let before = tokenizer.tokenize("Look at this picture:", false);
    let after = tokenizer.tokenize(" What colour is it?", false);
    let mut inputs: Vec<Input> = before.iter().map(|&id| Input::Token(id)).collect();
    inputs.extend(embd.chunks_exact(e).map(Input::Embedding));
    inputs.extend(after.iter().map(|&id| Input::Token(id)));
    let mut state = State::new(&model);
    let started = Instant::now();
    let hidden = if std::env::var_os("LOOK_ONE").is_some() {
        let mut hidden = Vec::new();
        for &input in &inputs {
            hidden = model.step(&mut state, input, None);
        }
        hidden
    } else {
        model.steps(&mut state, &inputs)
    };
    let logits = model.logits(&hidden);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    eprintln!(
        "{} positions ({} image) in {:.1} s on {}; image positions choose {} experts; top: {:?}",
        inputs.len(),
        embd.len() / e,
        started.elapsed().as_secs_f32(),
        model.device().unwrap_or_else(|| "the processor".into()),
        model.experts_for(true),
        &order[..5]
    );
    let bytes: Vec<u8> = hidden
        .iter()
        .chain(&logits)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    fs::write(out, bytes).expect("the output is written");
}
