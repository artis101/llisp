//! The model: Inkling 2 Mini's graph (`inkling2_loop`), read from a GGUF
//! file and evaluated one position at a time.
//!
//! This is the plain path. It runs on the processor in f32, expands
//! weights as it meets them and keeps nothing clever, so that it can be
//! read against the reference graph line by line and so that the device
//! kernels have something exact to be measured against. Speed is the
//! device layer's job.
//!
//! The graph is not a standard transformer. Briefly, per position:
//!
//! - 24 physical layers, of which layers 6 to 17 run three times. Each
//!   visit has its own cache slot (key/value history and convolution
//!   history), so there are 48 slots. Later passes receive "messages"
//!   mixed from the previous pass.
//! - Every sixth layer starts a new residual stream; the stream it ends
//!   joins a list of blocks that later layers attend over, across depth.
//! - Attention has no rotary positions. A learned relative-position table
//!   and a per-query sink logit are added to the scores, and four layers
//!   in every six see only the last 1024 positions.
//! - Keys, values and both sub-layer outputs pass through a causal
//!   convolution over the last four positions.
//! - The feed-forward is a mixture of 8 of 128 experts per position.

mod accel;
mod forward;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod graph;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod graph {
    //! No device graph on this platform: these cannot exist.
    use std::convert::Infallible;

    pub(crate) struct Graph(pub Infallible);
    pub(crate) struct DevState(pub Infallible);
}
mod mmap;

use std::{fmt, fs::File, path::Path, sync::Arc};

use crate::{
    gguf::{Gguf, GgufError, TensorInfo},
    quant::{self, Format},
};

use accel::{Accel, DevExperts, DevMatrix};
pub use forward::{Head, Input, Mark, State, Trace};
use mmap::Mmap;

/// Why a model could not be loaded.
#[derive(Debug)]
pub enum ModelError {
    Gguf(GgufError),
    Io(std::io::Error),
    /// The file is a GGUF file and not this model, or breaks its rules.
    Invalid(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Gguf(error) => write!(f, "{error}"),
            ModelError::Io(error) => write!(f, "model: {error}"),
            ModelError::Invalid(why) => write!(f, "model: {why}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<GgufError> for ModelError {
    fn from(error: GgufError) -> Self {
        ModelError::Gguf(error)
    }
}

impl From<std::io::Error> for ModelError {
    fn from(error: std::io::Error) -> Self {
        ModelError::Io(error)
    }
}

pub type Result<T> = std::result::Result<T, ModelError>;

fn invalid<T>(why: impl Into<String>) -> Result<T> {
    Err(ModelError::Invalid(why.into()))
}

/// The architecture this module evaluates.
pub const ARCHITECTURE: &str = "inkling2_loop";

/// The numbers the file gives the graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Hparams {
    pub n_embd: usize,
    /// Physical layers.
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    /// Taps of the short convolutions.
    pub n_conv: usize,
    /// Layers per residual block.
    pub block: usize,
    pub n_rel: usize,
    /// Distances with a row in the relative-position table.
    pub extent: usize,
    /// How far back a windowed layer sees.
    pub window: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub gate_rank: usize,
    pub vocab: usize,
    pub vocab_padded: usize,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub expert_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub softcap: f32,
}

impl Hparams {
    /// Cache slots: one per layer visit.
    pub fn slots(&self) -> usize {
        self.n_layer + (self.loop_count - 1) * (self.loop_end - self.loop_start)
    }

    /// Channels of one slot's convolution history: keys, values, the
    /// attention output and the feed-forward output.
    pub fn conv_channels(&self) -> usize {
        2 * self.kv_width() + 2 * self.n_embd
    }

    pub fn kv_width(&self) -> usize {
        self.head_dim * self.n_head_kv
    }

    pub fn q_width(&self) -> usize {
        self.head_dim * self.n_head
    }
}

/// A weight matrix expanded to f32, `rows` by `cols`, row after row.
pub(crate) struct Dense {
    pub rows: usize,
    pub cols: usize,
    /// Empty when the matrix lives on the device instead.
    pub w: Vec<f32>,
    pub dev: Option<DevMatrix>,
}

/// A matrix this large or larger goes to the device when there is one.
const DEVICE_FROM: usize = 1 << 19;

/// One layer's expert weights, left as the file has them: `experts`
/// matrices of `rows` by `cols`, one after another.
pub(crate) struct Experts {
    pub format: Format,
    pub rows: usize,
    pub cols: usize,
    /// Where the tensor's data starts in the file.
    pub start: usize,
    /// One factor per expert on the product, where the file has one.
    pub scale: Option<Vec<f32>>,
    pub dev: Option<DevExperts>,
}

/// What a looped layer needs on its second and third visit.
pub(crate) struct Loop {
    /// Four queries, for the Q, K, V and feed-forward messages.
    pub msg_query: Vec<f32>,
    pub down: [Dense; 4],
    pub gain: [Dense; 4],
    pub forget: [Dense; 4],
}

pub(crate) struct Layer {
    /// Sees every earlier position, where the others see a window.
    pub full: bool,
    pub wq: Dense,
    pub wk: Dense,
    pub wv: Dense,
    pub wo: Dense,
    pub gate: Dense,
    pub rel: Dense,
    pub sink: Dense,
    pub q_clip: Vec<f32>,
    pub rel_bias: Vec<f32>,
    pub rel_clip: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
    /// A windowed layer's one input norm.
    pub attn_norm: Option<Vec<f32>>,
    /// A full layer's three.
    pub qkv_norm: Option<[Vec<f32>; 3]>,
    /// A full layer's input-dependent convolution taps for K and V.
    pub conv_proj: Option<[Dense; 2]>,
    /// Depth-mixing queries for the attention input: none on layer 0, one
    /// on a windowed layer, three on a full one.
    pub attn_res_query: Option<Vec<f32>>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub router: Dense,
    pub probs_b: Option<Vec<f32>>,
    pub gate_up: Experts,
    pub down: Experts,
    pub looped: Option<Loop>,
}

/// A loaded model. Shared freely: evaluation state lives in [`State`].
pub struct Model {
    pub hp: Hparams,
    pub(crate) map: Arc<Mmap>,
    pub(crate) layers: Vec<Layer>,
    pub(crate) tok_embd: Experts,
    pub(crate) tok_norm: Vec<f32>,
    pub(crate) output: Dense,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) output_res_query: Vec<f32>,
    pub(crate) accel: Option<Accel>,
    /// The whole position on the device, when every large tensor is there.
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    pub(crate) graph: Option<graph::Graph>,
    /// How many experts an image's positions choose, when
    /// `LLISP_IMAGE_EXPERTS` asks for fewer than the file's count; text
    /// positions always choose the file's count. Read once, at load.
    pub(crate) image_experts: Option<usize>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model").field("hp", &self.hp).finish()
    }
}

/// Reads tensors out of the mapped file.
struct Loader<'a> {
    gguf: &'a Gguf,
    map: &'a [u8],
    owner: &'a Arc<Mmap>,
    accel: Option<&'a Accel>,
}

impl Loader<'_> {
    fn info(&self, name: &str) -> Result<&TensorInfo> {
        match self.gguf.tensor(name) {
            Some(info) => Ok(info),
            None => invalid(format!("tensor `{name}` is missing")),
        }
    }

    fn has(&self, name: &str) -> bool {
        self.gguf.tensor(name).is_some()
    }

    fn format(info: &TensorInfo) -> Result<Format> {
        match Format::from_ggml(info.kind.number) {
            Some(format) => Ok(format),
            None => invalid(format!(
                "tensor `{}` has type {}, which this runtime cannot decode",
                info.name, info.kind.name
            )),
        }
    }

    fn bytes(&self, info: &TensorInfo) -> Result<&[u8]> {
        let (start, end) = (info.start as usize, info.end() as usize);
        match self.map.get(start..end) {
            Some(bytes) => Ok(bytes),
            None => invalid(format!(
                "tensor `{}` runs past the end of the file",
                info.name
            )),
        }
    }

    /// Every value of a tensor, in the file's order, checked to be `len`.
    fn floats(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let info = self.info(name)?;
        if info.elements() != len as u64 {
            return invalid(format!(
                "tensor `{name}` has {} values, expected {len}",
                info.elements()
            ));
        }
        let format = Self::format(info)?;
        let bytes = self.bytes(info)?;
        let mut out = vec![0.0f32; len];
        // Rows are whole blocks, and so is the tensor.
        if len.is_multiple_of(format.block_values()) {
            quant::dequantize_blocks(format, bytes, &mut out);
            Ok(out)
        } else {
            invalid(format!("tensor `{name}` is not whole blocks"))
        }
    }

    /// A weight matrix `{cols, rows}` expanded to f32, keeping the first
    /// `keep` rows.
    fn dense_rows(&self, name: &str, cols: usize, rows: usize, keep: usize) -> Result<Dense> {
        let info = self.info(name)?;
        if info.dim(0) != cols as u64 || info.dim(1) != rows as u64 || info.dims.len() > 2 {
            return invalid(format!(
                "tensor `{name}` is {:?}, expected [{cols}, {rows}]",
                info.dims
            ));
        }
        let format = Self::format(info)?;
        let bytes = self.bytes(info)?;
        let row_bytes = format.row_bytes(cols);
        let device = self.accel.filter(|_| keep * cols >= DEVICE_FROM);
        // A format the device has a kernel for is used where it lies.
        if let Some(accel) = device.filter(|accel| accel.has(format)) {
            let dev = accel
                .matrix_in_file(self.owner, info.start as usize, keep * row_bytes, format)
                .map_err(|error| ModelError::Invalid(error.to_string()))?;
            // The device has its own copy, so the file's pages need not
            // stay with the process.
            #[cfg(target_os = "linux")]
            self.owner.release(info.start as usize, keep * row_bytes);
            return Ok(Dense {
                rows: keep,
                cols,
                w: Vec::new(),
                dev: Some(dev),
            });
        }
        let mut w = vec![0.0f32; keep * cols];
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let per = keep.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (chunk, out) in w.chunks_mut(per * cols).enumerate() {
                let from = chunk * per * row_bytes;
                let bytes = &bytes[from..from + out.len() / cols * row_bytes];
                scope.spawn(move || quant::dequantize_blocks(format, bytes, out));
            }
        });
        if let Some(accel) = device {
            let dev = accel
                .matrix_from(&w)
                .map_err(|error| ModelError::Invalid(error.to_string()))?;
            #[cfg(target_os = "linux")]
            self.owner.release(info.start as usize, keep * row_bytes);
            return Ok(Dense {
                rows: keep,
                cols,
                w: Vec::new(),
                dev: Some(dev),
            });
        }
        Ok(Dense {
            rows: keep,
            cols,
            w,
            dev: None,
        })
    }

    fn dense(&self, name: &str, cols: usize, rows: usize) -> Result<Dense> {
        self.dense_rows(name, cols, rows, rows)
    }

    /// A 3-D expert tensor `{cols, rows, experts}`, left in the file.
    fn experts(&self, name: &str, cols: usize, rows: usize, experts: usize) -> Result<Experts> {
        let info = self.info(name)?;
        let dims = [cols as u64, rows as u64, experts as u64];
        if (0..3).any(|axis| info.dim(axis) != dims[axis]) || info.dims.len() > 3 {
            return invalid(format!(
                "tensor `{name}` is {:?}, expected {dims:?}",
                info.dims
            ));
        }
        let format = Self::format(info)?;
        self.bytes(info)?;
        let scale_name = name.replace(".weight", ".scale");
        let scale = if scale_name != name && self.has(&scale_name) {
            Some(self.floats(&scale_name, experts)?)
        } else {
            None
        };
        let dev = match self.accel.filter(|accel| experts > 1 && accel.has(format)) {
            Some(accel) => Some(
                accel
                    .experts_in_file(self.owner, info.start as usize, info.bytes as usize)
                    .map_err(|error| ModelError::Invalid(error.to_string()))?,
            ),
            None => None,
        };
        #[cfg(target_os = "linux")]
        if dev.is_some() {
            self.owner.release(info.start as usize, info.bytes as usize);
        }
        Ok(Experts {
            format,
            rows,
            cols,
            start: info.start as usize,
            scale,
            dev,
        })
    }
}

impl Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Model> {
        let gguf = Gguf::open(path.as_ref())?;
        let map = Arc::new(Mmap::open(&File::open(path.as_ref())?)?);
        Model::load(&gguf, map)
    }

    fn load(gguf: &Gguf, map: Arc<Mmap>) -> Result<Model> {
        let arch = gguf.string("general.architecture").unwrap_or_default();
        if arch != ARCHITECTURE {
            return invalid(format!("architecture `{arch}` is not `{ARCHITECTURE}`"));
        }
        let key = |name: &str| format!("{ARCHITECTURE}.{name}");
        let int = |name: &str| -> Result<usize> {
            match gguf.integer(&key(name)) {
                Some(value) => Ok(value as usize),
                None => invalid(format!("`{}` is missing", key(name))),
            }
        };
        let float = |name: &str| -> Result<f32> {
            match gguf.get(&key(name)).and_then(|value| value.as_f64()) {
                Some(value) => Ok(value as f32),
                None => invalid(format!("`{}` is missing", key(name))),
            }
        };
        let hp = Hparams {
            n_embd: int("embedding_length")?,
            n_layer: int("block_count")?,
            // Per-layer arrays in the file, the same for every layer of
            // this model; the tensor shapes below check them.
            n_head: 24,
            n_head_kv: 8,
            head_dim: int("attention.key_length")?,
            n_expert: int("expert_count")?,
            n_expert_used: int("expert_used_count")?,
            n_ff_exp: int("expert_feed_forward_length")?,
            n_conv: int("shortconv.l_cache")?,
            block: int("attn_res.block_size")?,
            n_rel: int("attention.relative_length")?,
            extent: int("attention.relative_extent")?,
            window: int("attention.sliding_window")?,
            loop_start: int("loop.start")?,
            loop_end: int("loop.end")?,
            loop_count: int("loop.count")?,
            gate_rank: int("loop.gate_rank")?,
            vocab: int("vocab_size_unpadded")?,
            vocab_padded: int("vocab_size")?,
            rms_eps: float("attention.layer_norm_rms_epsilon")?,
            qk_clip: float("attention.qk_clip")?,
            rel_clip: float("attention.relative_clip")?,
            log_scale_floor: int("attention.log_scale_floor")? as f32,
            log_scale_alpha: float("attention.log_scale_alpha")?,
            expert_scale: float("expert_weights_scale")?,
            situ_beta: float("activation.situ_beta")?,
            situ_linear_beta: float("activation.situ_linear_beta")?,
            softcap: float("final_logit_softcapping").unwrap_or(0.0),
        };
        if hp.n_conv != 4
            || hp.block == 0
            || hp.loop_count < 2
            || hp.loop_start >= hp.loop_end
            || hp.loop_end > hp.n_layer
            || hp.extent != hp.window
            || hp.vocab > hp.vocab_padded
        {
            return invalid("the file's dimensions are not ones this runtime evaluates");
        }

        let image_experts = match std::env::var("LLISP_IMAGE_EXPERTS") {
            Err(_) => None,
            Ok(text) => match text.trim().parse::<usize>() {
                Ok(k) if (1..=hp.n_expert_used).contains(&k) => Some(k),
                _ => {
                    return invalid(format!(
                        "LLISP_IMAGE_EXPERTS is `{text}`, not a count from 1 to {}",
                        hp.n_expert_used
                    ));
                }
            },
        };
        let accel = Accel::open(hp.vocab, hp.n_embd, hp.n_ff_exp, hp.n_expert_used);
        let loader = Loader {
            gguf,
            map: &map,
            owner: &map,
            accel: accel.as_ref(),
        };
        let e = hp.n_embd;
        let (q, kv) = (hp.q_width(), hp.kv_width());
        let mut layers = Vec::with_capacity(hp.n_layer);
        for i in 0..hp.n_layer {
            let name = |part: &str| format!("blk.{i}.{part}");
            let weight = |part: &str| format!("blk.{i}.{part}.weight");
            let full = loader.has(&weight("attn_q_inp_norm"));
            let attn_res_query = match gguf.tensor(&weight("attn_res_query")) {
                Some(info) => Some(loader.floats(&info.name, info.elements() as usize)?),
                None => None,
            };
            if let Some(query) = &attn_res_query {
                let want = if full { 3 * e } else { e };
                if query.len() != want {
                    return invalid(format!("layer {i} has {} depth queries", query.len() / e));
                }
            }
            let looped = if (hp.loop_start..hp.loop_end).contains(&i) {
                let ctrl = |what: &str, cols: usize, rows: usize| -> Result<[Dense; 4]> {
                    let one = |c: &str| {
                        loader.dense(&weight(&format!("loop_{c}_ctrl_{what}")), cols, rows)
                    };
                    Ok([one("q")?, one("k")?, one("v")?, one("ffn")?])
                };
                Some(Loop {
                    msg_query: loader.floats(&weight("loop_msg_query"), 4 * e)?,
                    down: ctrl("down", 2 * e, hp.gate_rank)?,
                    gain: ctrl("gain", hp.gate_rank, e)?,
                    forget: ctrl("forget", hp.gate_rank, e)?,
                })
            } else {
                None
            };
            layers.push(Layer {
                full,
                wq: loader.dense(&weight("attn_q"), e, q)?,
                wk: loader.dense(&weight("attn_k"), e, kv)?,
                wv: loader.dense(&weight("attn_v"), e, kv)?,
                wo: loader.dense(&weight("attn_output"), q, e)?,
                gate: loader.dense(&weight("attn_gate"), e, q)?,
                rel: loader.dense(&weight("attn_rel"), e, hp.n_rel * hp.n_head)?,
                sink: loader.dense(&weight("attn_sink_proj"), e, hp.n_head)?,
                q_clip: loader.floats(&weight("attn_q_clip"), q)?,
                rel_bias: loader.floats(&weight("attn_rel_bias"), hp.n_rel * hp.extent)?,
                rel_clip: loader.floats(&weight("attn_rel_clip"), hp.n_rel * hp.n_head)?,
                k_conv: loader.floats(&weight("attn_k_conv"), hp.n_conv * kv)?,
                v_conv: loader.floats(&weight("attn_v_conv"), hp.n_conv * kv)?,
                attn_post_conv: loader.floats(&weight("attn_post_conv"), hp.n_conv * e)?,
                ffn_post_conv: loader.floats(&weight("ffn_post_conv"), hp.n_conv * e)?,
                attn_norm: if full {
                    None
                } else {
                    Some(loader.floats(&weight("attn_norm"), e)?)
                },
                qkv_norm: if full {
                    Some([
                        loader.floats(&weight("attn_q_inp_norm"), e)?,
                        loader.floats(&weight("attn_k_inp_norm"), e)?,
                        loader.floats(&weight("attn_v_inp_norm"), e)?,
                    ])
                } else {
                    None
                },
                conv_proj: if full {
                    let taps = hp.n_conv * hp.n_head_kv;
                    Some([
                        loader.dense(&weight("attn_k_conv_proj"), e, taps)?,
                        loader.dense(&weight("attn_v_conv_proj"), e, taps)?,
                    ])
                } else {
                    None
                },
                attn_res_query,
                ffn_res_query: loader.floats(&weight("ffn_res_query"), e)?,
                ffn_norm: loader.floats(&weight("ffn_norm"), e)?,
                router: loader.dense(&weight("ffn_gate_inp"), e, hp.n_expert)?,
                probs_b: if loader.has(&name("exp_probs_b.bias")) {
                    Some(loader.floats(&name("exp_probs_b.bias"), hp.n_expert)?)
                } else {
                    None
                },
                gate_up: loader.experts(
                    &weight("ffn_gate_up_exps"),
                    e,
                    2 * hp.n_ff_exp,
                    hp.n_expert,
                )?,
                down: loader.experts(&weight("ffn_down_exps"), hp.n_ff_exp, e, hp.n_expert)?,
                looped,
            });
        }
        // The embedding table is one "expert" of `vocab_padded` rows.
        let tok_embd = loader.experts("token_embd.weight", e, hp.vocab_padded, 1)?;
        let model = Model {
            tok_embd,
            tok_norm: loader.floats("token_embd_norm.weight", e)?,
            // Rows past the vocabulary are padding the graph drops.
            output: loader.dense_rows("output.weight", e, hp.vocab_padded, hp.vocab)?,
            output_norm: loader.floats("output_norm.weight", e)?,
            output_res_query: loader.floats("output_res_query.weight", e)?,
            layers,
            hp,
            map: Arc::clone(&map),
            accel: None,
            graph: None,
            image_experts,
        };
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let graph = match &accel {
            Some(accel) if std::env::var_os("LLISP_HYBRID").is_none() => {
                graph::Graph::new(&model, accel)
                    .map_err(|error| ModelError::Invalid(error.to_string()))?
            }
            _ => None,
        };
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let graph = None;
        Ok(Model {
            accel,
            graph,
            ..model
        })
    }

    /// Bytes the weights take: the mapped file, and what was expanded.
    pub fn bytes(&self) -> u64 {
        let dense = |d: &Dense| 4 * d.w.len() as u64;
        let layers: u64 = self
            .layers
            .iter()
            .map(|l| {
                [&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.rel]
                    .map(dense)
                    .iter()
                    .sum::<u64>()
            })
            .sum();
        self.map.len() as u64 + dense(&self.output) + layers
    }

    /// How many experts a position of this kind chooses: the file's count,
    /// or fewer for an image's where `LLISP_IMAGE_EXPERTS` asks for it.
    pub fn experts_for(&self, image: bool) -> usize {
        match self.image_experts {
            Some(k) if image => k,
            _ => self.hp.n_expert_used,
        }
    }

    /// The device the large products run on, if any.
    pub fn device(&self) -> Option<String> {
        self.accel.as_ref().map(Accel::name)
    }

    /// The physical layer a cache slot runs.
    pub fn layer_of(&self, slot: usize) -> usize {
        let hp = &self.hp;
        if slot < hp.n_layer {
            slot
        } else {
            hp.loop_start + (slot - hp.n_layer) % (hp.loop_end - hp.loop_start)
        }
    }
}
