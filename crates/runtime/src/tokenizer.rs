//! The tokenizer of the one model the runtime serves: text to token ids and
//! token ids back to bytes. The vocabulary, the token types and the merges
//! come from the model's GGUF file (`tokenizer.ggml.model = gpt2`,
//! `tokenizer.ggml.pre = inkling2`); nothing is taken from anywhere else.
//!
//! The target is not "a correct BPE tokenizer" but llama.cpp's, at commit
//! `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`, id for id: the model's prompt
//! cache, its chat template and every parity check assume those ids. Where
//! the reference does something a tokenizer written from the model's
//! original description would not, this does the same and says so:
//!
//! - Bytes that are not UTF-8 become U+FFFD, one per byte, before anything
//!   else looks at them ([`unicode`]).
//! - Words are cut by a regular expression that only knows upper from lower
//!   case for ASCII ([`split`]).
//! - A word that is a token is that token, whatever the merges say
//!   (`ignore_merges`, which the reference sets for `inkling2`).
//! - The merge list is used as a rank table and nothing more. In this model
//!   it is not a learned merge order: it lists every way to cut each token
//!   in two, ordered by the token's id.
//!
//! The code follows `src/llama-vocab.cpp` (`llama_vocab::impl::load`,
//! `tokenizer_st_partition`, `llm_tokenizer_bpe_session::tokenize`,
//! `token_to_piece`, `detokenize`) and `src/unicode.cpp`. It is the plain
//! reference path: clear before fast, though a prompt of a few thousand
//! tokens takes milliseconds.

mod split;
mod unicode;
mod unicode_flags;

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    fmt,
    path::Path,
};

use crate::gguf::{Gguf, GgufError};

/// `tokenizer.ggml.token_type` values (`enum llama_token_type`). Only
/// normal and control occur in the model; the others are handled as the
/// reference handles them so a file that has them is not misread.
const TYPE_UNKNOWN: i64 = 2;
const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;

/// What the reference starts a BPE vocabulary's end-of-sequence id at before
/// the file says otherwise.
const DEFAULT_EOS: u32 = 11;

/// Why a tokenizer could not be built from a file.
#[derive(Debug)]
pub enum TokenizerError {
    /// The file could not be read.
    Gguf(GgufError),
    /// The file holds a tokenizer this one does not implement.
    Unsupported(String),
    /// The file's tokenizer data breaks its own rules.
    Invalid(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::Gguf(error) => write!(f, "tokenizer: {error}"),
            TokenizerError::Unsupported(what) => write!(f, "tokenizer: not supported: {what}"),
            TokenizerError::Invalid(why) => write!(f, "tokenizer: {why}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<GgufError> for TokenizerError {
    fn from(error: GgufError) -> Self {
        TokenizerError::Gguf(error)
    }
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

/// GPT-2's byte alphabet: the code point each byte is written as in token
/// texts and merges, so that every token is printable text. Printable
/// Latin-1 bytes are themselves; the 68 others take U+0100 onward in byte
/// order (`unicode_byte_to_utf8_map` in `src/unicode.cpp`). A newline is
/// U+010A and a space is U+0120.
fn byte_alphabet() -> [u32; 256] {
    let mut alphabet = [0u32; 256];
    let mut next = 0x100;
    for byte in 0..=255u8 {
        let itself = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        alphabet[usize::from(byte)] = if itself {
            u32::from(byte)
        } else {
            next += 1;
            next - 1
        };
    }
    alphabet
}

/// A piece of the text being tokenized: a special token found in it, or the
/// bytes between two of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fragment {
    Token(u32),
    Raw { start: usize, end: usize },
}

/// One symbol of a word during BPE: a slice of the word and its neighbours
/// in the list of symbols still standing. A symbol merged into the one on
/// its left has `len` 0.
struct Symbol {
    prev: Option<usize>,
    next: Option<usize>,
    start: usize,
    len: usize,
}

/// Pairs waiting to be merged, lowest rank first and then leftmost:
/// (rank, left symbol, right symbol, their joined length when pushed).
type Queue = BinaryHeap<Reverse<(u32, usize, usize, usize)>>;

/// The vocabulary and everything derived from it at load.
pub struct Tokenizer {
    /// Token texts as the file has them, in the byte alphabet.
    texts: Vec<Vec<u8>>,
    /// `tokenizer.ggml.token_type` for each id.
    types: Vec<i64>,
    /// What each id prints as: the bytes a normal token stands for, or a
    /// special token's text.
    pieces: Vec<Vec<u8>>,
    /// Text to id, over every token.
    ids: HashMap<Vec<u8>, u32>,
    /// Merge to rank. The key is the merge as the file has it,
    /// `left`, a space, `right`.
    ranks: HashMap<Vec<u8>, u32>,
    /// Each byte in the byte alphabet, as UTF-8.
    byte_text: Vec<Vec<u8>>,
    /// The ids searched for in text when special tokens are parsed, longest
    /// text first.
    specials: Vec<u32>,
    eos: Option<u32>,
    eot: Option<u32>,
    pad: Option<u32>,
    linefeed: Option<u32>,
    /// The ids that end generation, sorted.
    eog: Vec<u32>,
}

impl Tokenizer {
    /// The tokenizer of the model file at `path`. Reads the header region
    /// only.
    pub fn open(path: impl AsRef<Path>) -> Result<Tokenizer> {
        Tokenizer::load(&Gguf::open(path)?)
    }

    /// The tokenizer an open model file describes.
    pub fn load(gguf: &Gguf) -> Result<Tokenizer> {
        let model = gguf.string("tokenizer.ggml.model").unwrap_or("");
        let pre = gguf.string("tokenizer.ggml.pre").unwrap_or("");
        if model != "gpt2" || pre != "inkling2" {
            return Err(TokenizerError::Unsupported(format!(
                "tokenizer model `{model}` with pre-tokenizer `{pre}`; only `gpt2` with `inkling2` is"
            )));
        }
        // The reference would apply these if they were set. The model sets
        // none of them, so none of them is implemented: refuse, rather than
        // tokenize differently without saying so.
        for key in [
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
            "tokenizer.ggml.add_space_prefix",
            "tokenizer.ggml.clean_spaces",
        ] {
            if gguf.get(key).and_then(|value| value.as_bool()) == Some(true) {
                return Err(TokenizerError::Unsupported(format!("`{key}` is set")));
            }
        }

        let Some(texts) = gguf.string_array("tokenizer.ggml.tokens")? else {
            return Err(TokenizerError::Invalid(
                "the file has no `tokenizer.ggml.tokens`".into(),
            ));
        };
        // Without types every token is normal, as in the reference.
        let types = match gguf.integer_array("tokenizer.ggml.token_type")? {
            Some(types) if types.len() == texts.len() => types,
            Some(types) => {
                return Err(TokenizerError::Invalid(format!(
                    "{} token types for {} tokens",
                    types.len(),
                    texts.len()
                )));
            }
            None => vec![1; texts.len()],
        };
        let Some(merges) = gguf.string_array("tokenizer.ggml.merges")? else {
            return Err(TokenizerError::Invalid(
                "the file has no `tokenizer.ggml.merges`".into(),
            ));
        };
        let id = |key: &str| -> Result<Option<u32>> {
            match gguf.integer(key) {
                None => Ok(None),
                Some(id) if (id as usize) < texts.len() => Ok(Some(id as u32)),
                Some(id) => Err(TokenizerError::Invalid(format!(
                    "`{key}` is {id}, and there are {} tokens",
                    texts.len()
                ))),
            }
        };
        let eos = id("tokenizer.ggml.eos_token_id")?;
        let eot = id("tokenizer.ggml.eot_token_id")?;
        let pad = id("tokenizer.ggml.padding_token_id")?;
        Tokenizer::from_parts(texts, types, merges, eos, eot, pad)
    }

    /// Build from what the file holds. `eos`, `eot` and `pad` are the file's
    /// `tokenizer.ggml.{eos,eot,padding}_token_id`, when it has them.
    fn from_parts(
        texts: Vec<Vec<u8>>,
        types: Vec<i64>,
        merges: Vec<Vec<u8>>,
        eos: Option<u32>,
        eot: Option<u32>,
        pad: Option<u32>,
    ) -> Result<Tokenizer> {
        if texts.is_empty() || u32::try_from(texts.len()).is_err() {
            return Err(TokenizerError::Invalid(format!("{} tokens", texts.len())));
        }

        // Text to id. A text that appears twice keeps its last id, as the
        // reference's `token_to_id[text] = id` does.
        let mut ids = HashMap::with_capacity(texts.len());
        for (id, text) in texts.iter().enumerate() {
            ids.insert(text.clone(), id as u32);
        }

        // Merge to rank (`load_bpe_ranks`). The reference cuts each merge at
        // the first space after its first byte and keys the rank by the two
        // halves; a pair is later looked up only with halves that hold no
        // space, and such a pair matches a merge exactly when `left`, a
        // space, `right` is the merge as written. So the merge itself is the
        // key. One with no space to cut at can never be looked up. A merge
        // listed twice keeps its first rank (`emplace`).
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.into_iter().enumerate() {
            if merge.iter().skip(1).any(|&byte| byte == b' ') {
                ranks.entry(merge).or_insert(rank as u32);
            }
        }

        let alphabet = byte_alphabet();
        let byte_text: Vec<Vec<u8>> = alphabet
            .iter()
            .map(|&cp| {
                let mut text = Vec::new();
                unicode::encode(cp, &mut text);
                text
            })
            .collect();
        let mut byte_of: HashMap<u32, u8> = HashMap::with_capacity(256);
        for (byte, &cp) in alphabet.iter().enumerate() {
            byte_of.insert(cp, byte as u8);
        }

        // What each token prints as (`token_to_piece` for a BPE vocabulary,
        // cached by the reference the same way).
        let special = |kind: i64| matches!(kind, TYPE_UNKNOWN | TYPE_CONTROL | TYPE_USER_DEFINED);
        let pieces: Vec<Vec<u8>> = texts
            .iter()
            .zip(&types)
            .map(|(text, &kind)| {
                if special(kind) {
                    text.clone()
                } else {
                    decode_text(text, &byte_of)
                }
            })
            .collect();

        // The tokens looked for in text, longest first so that no token is
        // found inside a longer one. The reference's sort is not stable;
        // this one is, which can only matter if one special token's text
        // could be found where another's starts, and none can in the model.
        let mut specials: Vec<u32> = (0..texts.len() as u32)
            .filter(|&id| special(types[id as usize]))
            .collect();
        specials.sort_by_key(|&id| Reverse(texts[id as usize].len()));

        // The reference starts `eos` at 11 for BPE and the file overrides it.
        let eos = eos.or(Some(DEFAULT_EOS).filter(|&id| (id as usize) < texts.len()));
        // The reference's end-of-turn search by text: with no id in the
        // file, `<|endoftext|>` would become it. (Its list has more names;
        // this is the only one the model's vocabulary has.)
        let endoftext = ids.get(b"<|endoftext|>".as_slice()).copied();
        let eot = eot.or(endoftext);

        // What ends generation: tokens the reference knows by their text,
        // of which the model has one, and then `eos` and `eot` whatever
        // they are called. `<|end_message|>` is not among them.
        let mut eog: Vec<u32> = endoftext.into_iter().chain(eos).chain(eot).collect();
        eog.sort_unstable();
        eog.dedup();

        let mut tokenizer = Tokenizer {
            texts,
            types,
            pieces,
            ids,
            ranks,
            byte_text,
            specials,
            eos,
            eot,
            pad,
            linefeed: None,
            eog,
        };
        tokenizer.linefeed = tokenizer.tokenize("\n", false).first().copied();
        Ok(tokenizer)
    }

    /// How many tokens there are. Ids run from 0 to one less.
    pub fn len(&self) -> usize {
        self.texts.len()
    }

    /// Never true: a tokenizer without tokens is refused at load.
    pub fn is_empty(&self) -> bool {
        self.texts.is_empty()
    }

    /// The token ids of `text`.
    ///
    /// With `parse_special`, a special token written out in the text
    /// (`<|end_message|>`) becomes that token's id, and the text on either
    /// side of it is tokenized on its own, as if the other side were not
    /// there. Without, it is text like any other. This is how a rendered
    /// chat template is tokenized (`true`) and how text that must not be
    /// able to forge a turn boundary can be (`false`).
    ///
    /// Nothing is added at either end: the model has no beginning-of-text
    /// token, so the reference's `add_special` changes nothing. The text
    /// need not be UTF-8; see the module documentation for what happens to
    /// bytes that are not.
    pub fn tokenize(&self, text: impl AsRef<[u8]>, parse_special: bool) -> Vec<u32> {
        let text = text.as_ref();
        let mut out = Vec::new();
        for fragment in self.partition(text, parse_special) {
            match fragment {
                Fragment::Token(id) => out.push(id),
                Fragment::Raw { start, end } => {
                    for word in split::words(&text[start..end]) {
                        self.encode_word(&word, &mut out);
                    }
                }
            }
        }
        out
    }

    /// Cut `text` at the special tokens written in it
    /// (`tokenizer_st_partition`): for each special token, longest first,
    /// every occurrence in every piece that is still text, left to right.
    fn partition(&self, text: &[u8], parse_special: bool) -> Vec<Fragment> {
        let mut fragments = vec![Fragment::Raw {
            start: 0,
            end: text.len(),
        }];
        for &id in &self.specials {
            let kind = self.types[id as usize];
            // A user-defined token is found even when specials are not
            // parsed. The model has none.
            if !parse_special && matches!(kind, TYPE_CONTROL | TYPE_UNKNOWN) {
                continue;
            }
            let needle = self.texts[id as usize].as_slice();
            if needle.is_empty() {
                continue;
            }
            let mut next = Vec::with_capacity(fragments.len());
            for fragment in fragments {
                let Fragment::Raw { mut start, end } = fragment else {
                    next.push(fragment);
                    continue;
                };
                while let Some(found) = find(&text[start..end], needle) {
                    let found = start + found;
                    if found > start {
                        next.push(Fragment::Raw { start, end: found });
                    }
                    next.push(Fragment::Token(id));
                    start = found + needle.len();
                }
                if start < end {
                    next.push(Fragment::Raw { start, end });
                }
            }
            fragments = next;
        }
        fragments
    }

    /// The ids of one word (`llm_tokenizer_bpe_session::tokenize`, the part
    /// inside its loop over words).
    fn encode_word(&self, word: &[u8], out: &mut Vec<u32>) {
        // The word in the byte alphabet, which is what tokens and merges
        // are written in.
        let mut text = Vec::with_capacity(word.len() * 2);
        for &byte in word {
            text.extend_from_slice(&self.byte_text[usize::from(byte)]);
        }

        // `ignore_merges`: a word that is a token is that token. The merges
        // would not always arrive at it, and some tokens have no merge.
        if let Some(&id) = self.ids.get(&text) {
            out.push(id);
            return;
        }

        // One symbol per character of the byte-alphabet text, which is one
        // per byte of the word. The length is read off the lead byte
        // (`unicode_len_utf8`) and cut to what is left.
        let mut symbols: Vec<Symbol> = Vec::with_capacity(word.len());
        let mut start = 0;
        while start < text.len() {
            let len = match text[start] >> 4 {
                0xC | 0xD => 2,
                0xE => 3,
                0xF => 4,
                _ => 1,
            }
            .min(text.len() - start);
            let index = symbols.len();
            symbols.push(Symbol {
                prev: index.checked_sub(1),
                next: (start + len < text.len()).then_some(index + 1),
                start,
                len,
            });
            start += len;
        }

        // Merge the neighbouring pair with the lowest rank, the leftmost of
        // them when several have it, until no pair has a rank. The queue
        // holds (rank, left, right, joined length); an entry whose symbols
        // have changed since it was pushed no longer has that length.
        let mut queue = Queue::new();
        let mut key = Vec::new();
        let mut offer =
            |queue: &mut Queue, symbols: &[Symbol], left: Option<usize>, right: Option<usize>| {
                let (Some(left), Some(right)) = (left, right) else {
                    return;
                };
                let (l, r) = (&symbols[left], &symbols[right]);
                key.clear();
                key.extend_from_slice(&text[l.start..l.start + l.len]);
                key.push(b' ');
                key.extend_from_slice(&text[r.start..r.start + r.len]);
                if let Some(&rank) = self.ranks.get(&key) {
                    queue.push(Reverse((rank, left, right, l.len + r.len)));
                }
            };
        for right in 1..symbols.len() {
            offer(&mut queue, &symbols, Some(right - 1), Some(right));
        }
        while let Some(Reverse((_, left, right, joined))) = queue.pop() {
            let (l, r) = (&symbols[left], &symbols[right]);
            if l.len == 0 || r.len == 0 || l.len + r.len != joined {
                continue;
            }
            let after = r.next;
            symbols[left].len = joined;
            symbols[left].next = after;
            symbols[right].len = 0;
            if let Some(after) = after {
                symbols[after].prev = Some(left);
            }
            offer(&mut queue, &symbols, symbols[left].prev, Some(left));
            offer(&mut queue, &symbols, Some(left), after);
        }

        for symbol in symbols.iter().filter(|symbol| symbol.len > 0) {
            let piece = &text[symbol.start..symbol.start + symbol.len];
            if let Some(&id) = self.ids.get(piece) {
                out.push(id);
                continue;
            }
            // The reference's fallback: each byte of the symbol on its own,
            // dropped when no token is that one byte. It cannot happen with
            // the model, where every symbol and every merge is a token.
            for byte in piece {
                if let Some(&id) = self.ids.get(std::slice::from_ref(byte)) {
                    out.push(id);
                }
            }
        }
    }

    /// The bytes token `id` stands for, with a special token given as its
    /// text (`<|end_message|>`). One token need not be whole characters: a
    /// character's bytes can be spread over several, so join pieces before
    /// reading them as text (see [`StreamDecoder`]).
    ///
    /// An id outside the vocabulary gives nothing; the reference throws.
    pub fn token_to_piece(&self, id: u32) -> &[u8] {
        self.pieces.get(id as usize).map_or(&[], Vec::as_slice)
    }

    /// As [`Tokenizer::token_to_piece`], but a control token gives nothing:
    /// the reference's `special = false`, which is how generated text is
    /// shown to a user.
    pub fn token_to_text(&self, id: u32) -> &[u8] {
        if self.is_control(id) {
            return &[];
        }
        self.token_to_piece(id)
    }

    /// The bytes of a run of tokens: their pieces, joined. Nothing is
    /// trimmed or cleaned up, so `detokenize(tokenize(text))` is `text`
    /// again, with U+FFFD where `text` was not UTF-8.
    pub fn detokenize(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter()
            .flat_map(|&id| self.token_to_piece(id))
            .copied()
            .collect()
    }

    /// As [`Tokenizer::detokenize`] with control tokens left out.
    pub fn detokenize_text(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter()
            .flat_map(|&id| self.token_to_text(id))
            .copied()
            .collect()
    }

    /// The id of the special token written exactly as `text`
    /// (`<|message_user|>`, `<|content_text|>`, `<|end_message|>`, ...).
    /// `None` for anything else, a normal token included.
    pub fn special(&self, text: &str) -> Option<u32> {
        let id = *self.ids.get(text.as_bytes())?;
        self.specials.contains(&id).then_some(id)
    }

    /// End of sequence: `<|content_model_end_sampling|>` in the model.
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    /// End of turn; the same token as [`Tokenizer::eos`] in the model.
    pub fn eot(&self) -> Option<u32> {
        self.eot
    }

    /// Padding: `<|endoftext|>` in the model.
    pub fn pad(&self) -> Option<u32> {
        self.pad
    }

    /// Beginning of text. The model has none, and nothing is prepended.
    pub fn bos(&self) -> Option<u32> {
        None
    }

    /// The first token of a newline on its own.
    pub fn linefeed(&self) -> Option<u32> {
        self.linefeed
    }

    /// Whether generation stops at this token. In the model that is
    /// `<|endoftext|>` and `<|content_model_end_sampling|>`.
    pub fn is_eog(&self, id: u32) -> bool {
        self.eog.binary_search(&id).is_ok()
    }

    /// The ids generation stops at, sorted.
    pub fn eog_ids(&self) -> &[u32] {
        &self.eog
    }

    /// Whether the token is a control token: one the model's format is made
    /// of, hidden when text is shown.
    pub fn is_control(&self, id: u32) -> bool {
        self.types
            .get(id as usize)
            .is_some_and(|&kind| matches!(kind, TYPE_CONTROL | TYPE_UNKNOWN))
    }
}

/// Where `needle` first appears in `text`.
fn find(text: &[u8], needle: &[u8]) -> Option<usize> {
    text.windows(needle.len())
        .position(|window| window == needle)
}

/// A normal token's text back to the bytes it stands for
/// (`llama_decode_text`): each code point of the byte alphabet is one byte.
/// A code point outside the alphabet is written out the way the reference
/// writes it; the model has no such token.
fn decode_text(text: &[u8], byte_of: &HashMap<u32, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for cp in unicode::decode(text) {
        match byte_of.get(&cp) {
            Some(&byte) => out.push(byte),
            None => {
                let mut utf8 = Vec::new();
                unicode::encode(cp, &mut utf8);
                out.extend_from_slice(b"[UNK_BYTE_0x");
                for byte in utf8 {
                    out.extend_from_slice(format!("{byte:02x}").as_bytes());
                }
                out.extend_from_slice(text);
                out.push(b']');
            }
        }
    }
    out
}

/// How much of `text` can be shown: all of it, or all but a character cut
/// short at the very end.
///
/// This is the reference server's `validate_utf8`
/// (`tools/server/server-common.cpp`), kept as it is so streamed text breaks
/// in the same places. It looks at the last four bytes for a lead byte with
/// fewer bytes after it than it calls for. It does not check that the text
/// is UTF-8.
pub fn complete_len(text: &[u8]) -> usize {
    let len = text.len();
    for back in 1..=len.min(4) {
        let byte = text[len - back];
        let needs = if byte & 0xE0 == 0xC0 {
            2
        } else if byte & 0xF0 == 0xE0 {
            3
        } else if byte & 0xF8 == 0xF0 {
            4
        } else {
            continue;
        };
        if back < needs {
            return len - back;
        }
    }
    len
}

/// Joins the pieces of generated tokens into text that can be sent as it
/// grows. A character whose bytes are split across tokens is held back
/// until a piece completes it.
///
/// It behaves as the reference server does when it streams: after each
/// piece, either everything not yet sent goes out, or, when the text so far
/// ends in a cut character ([`complete_len`]), nothing does.
#[derive(Debug, Default)]
pub struct StreamDecoder {
    held: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        StreamDecoder::default()
    }

    /// Add one token's piece and take what can now be sent: empty while a
    /// character is incomplete. What comes out is whole characters when the
    /// model produces UTF-8; it is not checked to be.
    pub fn push(&mut self, piece: &[u8]) -> Vec<u8> {
        self.held.extend_from_slice(piece);
        if complete_len(&self.held) < self.held.len() {
            return Vec::new();
        }
        std::mem::take(&mut self.held)
    }

    /// The bytes held back so far.
    pub fn pending(&self) -> &[u8] {
        &self.held
    }

    /// End the stream and take what was still held back: the start of a
    /// character that never completed. The reference drops it when
    /// streaming and keeps it in a response sent whole.
    pub fn finish(self) -> Vec<u8> {
        self.held
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{fs, path::PathBuf, time::Instant};

    use super::*;

    // Fixture lines are JSON objects of a fixed, flat shape, read here
    // without a JSON parser: strings are hex, so nothing is escaped.

    /// The raw text of `key`'s value in one fixture line.
    pub(crate) fn field<'a>(line: &'a str, key: &str) -> &'a str {
        let marker = format!("\"{key}\":");
        let at = line
            .find(&marker)
            .unwrap_or_else(|| panic!("no `{key}` in {line}"))
            + marker.len();
        let rest = &line[at..];
        let end = match rest.as_bytes()[0] {
            b'"' => return &rest[1..1 + rest[1..].find('"').unwrap()],
            b'[' => return &rest[1..rest.find(']').unwrap()],
            _ => rest.find([',', '}']).unwrap(),
        };
        &rest[..end]
    }

    pub(crate) fn hex(text: &str) -> Vec<u8> {
        assert!(text.len().is_multiple_of(2), "odd hex: {text}");
        (0..text.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
            .collect()
    }

    /// An array of hex strings.
    pub(crate) fn strings(line: &str, key: &str) -> Vec<Vec<u8>> {
        field(line, key)
            .split(',')
            .filter(|item| !item.is_empty())
            .map(|item| hex(item.trim_matches('"')))
            .collect()
    }

    fn numbers(line: &str, key: &str) -> Vec<u32> {
        field(line, key)
            .split(',')
            .filter(|item| !item.is_empty())
            .map(|item| item.trim().parse().unwrap())
            .collect()
    }

    /// The model's tokenizer, when `LLISP_MODEL` names the model file.
    fn model(test: &str) -> Option<Tokenizer> {
        let Some(path) = std::env::var_os("LLISP_MODEL") else {
            println!("{test}: skipped: LLISP_MODEL not set");
            return None;
        };
        let started = Instant::now();
        let tokenizer = Tokenizer::open(&path).expect("LLISP_MODEL should be the model file");
        println!(
            "{test}: loaded {} tokens and {} merges in {:?}",
            tokenizer.len(),
            tokenizer.ranks.len(),
            started.elapsed()
        );
        Some(tokenizer)
    }

    /// The directory of reference outputs, when `LLISP_PARITY_DIR` is set.
    fn parity(test: &str) -> Option<PathBuf> {
        let Some(dir) = std::env::var_os("LLISP_PARITY_DIR") else {
            println!("{test}: skipped: LLISP_PARITY_DIR not set");
            return None;
        };
        Some(PathBuf::from(dir).join("tokenizer"))
    }

    /// Check every line of a file of cases written by the reference:
    /// `hex` (the text), `parse_special`, `ids`, and what the reference
    /// detokenizes those ids to with special tokens shown (`detok`) and
    /// hidden (`detok_plain`). Returns the number of cases and tokens.
    fn check_cases(tokenizer: &Tokenizer, cases: &str) -> (usize, usize) {
        let (mut count, mut tokens, mut wrong) = (0, 0, 0);
        for line in cases.lines().filter(|line| !line.is_empty()) {
            let text = hex(field(line, "hex"));
            let parse_special = field(line, "parse_special") == "true";
            let expected = numbers(line, "ids");
            let ids = tokenizer.tokenize(&text, parse_special);
            count += 1;
            tokens += expected.len();
            let same = ids == expected
                && tokenizer.detokenize(&expected) == hex(field(line, "detok"))
                && tokenizer.detokenize_text(&expected) == hex(field(line, "detok_plain"));
            if !same {
                wrong += 1;
                if wrong <= 10 {
                    let shown = String::from_utf8_lossy(&text);
                    let shown: String = shown.chars().take(120).collect();
                    println!("WRONG (parse_special {parse_special}): {shown:?}");
                    let at = ids
                        .iter()
                        .zip(&expected)
                        .take_while(|(a, b)| a == b)
                        .count();
                    let window =
                        |ids: &[u32]| ids[at.min(ids.len())..(at + 8).min(ids.len())].to_vec();
                    println!(
                        "  first difference at token {at}: {:?} expected {:?}",
                        window(&ids),
                        window(&expected)
                    );
                }
            }
            // With special tokens not parsed, the text comes back: as it
            // was when it was UTF-8, else as the reference decoded it.
            if !parse_special {
                let mut decoded = Vec::new();
                for cp in unicode::decode(&text) {
                    unicode::encode(cp, &mut decoded);
                }
                assert_eq!(tokenizer.detokenize(&ids), decoded, "round trip");
            }
        }
        assert_eq!(
            wrong, 0,
            "{wrong} of {count} cases differ from the reference"
        );
        (count, tokens)
    }

    #[test]
    fn the_byte_alphabet() {
        let alphabet = byte_alphabet();
        assert_eq!(alphabet[usize::from(b'A')], 0x41);
        assert_eq!(alphabet[0x00], 0x100);
        assert_eq!(alphabet[0x0A], 0x10A);
        assert_eq!(alphabet[0x20], 0x120);
        assert_eq!(alphabet[0x7F], 0x121);
        assert_eq!(alphabet[0x80], 0x122);
        assert_eq!(alphabet[0xA0], 0x142);
        assert_eq!(alphabet[0xA1], 0xA1);
        assert_eq!(alphabet[0xAD], 0x143);
        assert_eq!(alphabet[0xFF], 0xFF);
        let mut seen = alphabet.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 256);
    }

    /// A vocabulary small enough to follow by hand: the 256 bytes in byte
    /// order, a few longer tokens, two control tokens.
    fn small() -> Tokenizer {
        let alphabet = byte_alphabet();
        let mut texts: Vec<Vec<u8>> = alphabet
            .iter()
            .map(|&cp| {
                let mut text = Vec::new();
                unicode::encode(cp, &mut text);
                text
            })
            .collect();
        let mut types = vec![1i64; 256];
        // 256.. in this order.
        for text in ["ab", "bc", "abc", "Ġa", "xyz", "cd"] {
            texts.push(text.as_bytes().to_vec());
            types.push(1);
        }
        for text in ["<|end|>", "<|end_of_it|>"] {
            texts.push(text.as_bytes().to_vec());
            types.push(TYPE_CONTROL);
        }
        // Rank is position. "b c" outranks "a b"; "xyz" has no merge.
        let merges = ["b c", "a b", "a bc", "ab c", "Ġ a", "c d"]
            .iter()
            .map(|merge| merge.as_bytes().to_vec())
            .collect();
        Tokenizer::from_parts(texts, types, merges, Some(262), None, Some(263)).unwrap()
    }

    #[test]
    fn merges_go_by_rank_then_from_the_left() {
        let t = small();
        let (a, b, c, d) = (
            u32::from(b'a'),
            u32::from(b'b'),
            u32::from(b'c'),
            u32::from(b'd'),
        );
        let (ab, bc, abc, cd) = (256, 257, 258, 261);
        // A word that is a token is that token, without merging.
        assert_eq!(t.tokenize("abc", false), [abc]);
        assert_eq!(t.tokenize("xyz", false), [260]);
        // "b c" first, then "a bc", then nothing joins "abc" and "d".
        assert_eq!(t.tokenize("abcd", false), [abc, d]);
        // "b c" first leaves "a bc d"... and "bc d" has no rank.
        assert_eq!(t.tokenize("bcd", false), [bc, d]);
        // The same rank twice: the left pair goes first, and the entry for
        // the pair it took a symbol from is stale.
        assert_eq!(t.tokenize("abab", false), [ab, ab]);
        assert_eq!(t.tokenize("bcbc", false), [bc, bc]);
        assert_eq!(t.tokenize("cdc", false), [cd, c]);
        assert_eq!(t.tokenize("ba", false), [b, a]);
        // A space before a letter belongs to the word.
        assert_eq!(t.tokenize("a a", false), [a, 259]);
    }

    #[test]
    fn special_tokens_are_found_only_when_asked() {
        let t = small();
        let (end, end_of_it) = (262, 263);
        let a = u32::from(b'a');
        assert_eq!(t.tokenize("a<|end|>a", true), [a, end, a]);
        assert_eq!(
            t.tokenize("<|end|><|end_of_it|><|end|>", true),
            [end, end_of_it, end]
        );
        assert_eq!(t.tokenize("<|end_of_it|>", true), [end_of_it]);
        let plain = t.tokenize("a<|end|>a", false);
        assert!(!plain.contains(&end) && plain.len() > 3);
        assert_eq!(t.detokenize(&plain), b"a<|end|>a");
        // Each side of a special token is tokenized as if it were alone:
        // "  " before the token is the end of its text, so it stays whole,
        // where before a letter its second space would go to the letter.
        let space = t.ids[&t.byte_text[0x20]];
        assert_eq!(t.tokenize("  <|end|>", true), [space, space, end]);
        assert_eq!(t.tokenize("  a", false), [space, 259]);

        assert_eq!(t.special("<|end|>"), Some(end));
        assert_eq!(t.special("ab"), None);
        assert_eq!(t.special("<|nope|>"), None);
        assert!(t.is_control(end) && !t.is_control(a));
        assert_eq!(t.eos(), Some(end));
        assert_eq!(t.pad(), Some(end_of_it));
        assert!(t.is_eog(end) && !t.is_eog(end_of_it));
    }

    #[test]
    fn pieces_are_bytes() {
        let t = small();
        assert_eq!(t.token_to_piece(259), b" a");
        assert_eq!(t.token_to_piece(262), b"<|end|>");
        assert_eq!(t.token_to_text(262), b"");
        assert_eq!(t.token_to_piece(9999), b"");
        // Every byte has a token and comes back as itself.
        let bytes: Vec<u8> = (0..=255).collect();
        for &byte in &bytes {
            let id = t.ids[&t.byte_text[usize::from(byte)]];
            assert_eq!(t.token_to_piece(id), [byte]);
        }
        // Text that is not UTF-8 comes back with U+FFFD for each bad byte.
        let ids = t.tokenize([b'a', 0xFF, b'b'], false);
        assert_eq!(t.detokenize(&ids), b"a\xEF\xBF\xBDb");
        assert_eq!(t.detokenize(&t.tokenize("", true)), b"");
        assert_eq!(t.detokenize_text(&[u32::from(b'a'), 262, 259]), b"a a");
    }

    #[test]
    fn a_stream_holds_back_a_cut_character() {
        assert_eq!(complete_len(b""), 0);
        assert_eq!(complete_len(b"abc"), 3);
        assert_eq!(complete_len("é".as_bytes()), 2);
        assert_eq!(complete_len(&[b'a', 0xC3]), 1);
        assert_eq!(complete_len(&[0xE2, 0x82]), 0);
        assert_eq!(complete_len(&[b'a', 0xF0, 0x9F, 0x98]), 1);
        assert_eq!(complete_len("😀".as_bytes()), 4);
        // Not a validator: a stray continuation byte passes.
        assert_eq!(complete_len(&[b'a', 0x80]), 2);

        let mut stream = StreamDecoder::new();
        assert_eq!(stream.push(b"a"), b"a");
        assert_eq!(stream.push(&[0xF0, 0x9F]), b"");
        assert_eq!(stream.push(&[0x98]), b"");
        assert_eq!(stream.pending(), [0xF0, 0x9F, 0x98]);
        assert_eq!(stream.push(&[0x80, b'!']), "😀!".as_bytes());
        assert_eq!(stream.push(b""), b"");
        assert_eq!(stream.push(&[b'x', 0xC3]), b"");
        assert_eq!(stream.finish(), [b'x', 0xC3]);
    }

    /// One GGUF file with the small vocabulary's shape, written by hand, to
    /// check the path from a file to a tokenizer.
    #[test]
    fn loads_from_a_file() {
        fn string(out: &mut Vec<u8>, text: &[u8]) {
            out.extend_from_slice(&(text.len() as u64).to_le_bytes());
            out.extend_from_slice(text);
        }
        fn key(out: &mut Vec<u8>, name: &str, kind: u32) {
            string(out, name.as_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
        }
        fn array(out: &mut Vec<u8>, name: &str, element: u32, len: usize) {
            key(out, name, 9);
            out.extend_from_slice(&element.to_le_bytes());
            out.extend_from_slice(&(len as u64).to_le_bytes());
        }
        let small = small();
        let mut merges: Vec<(&Vec<u8>, &u32)> = small.ranks.iter().collect();
        merges.sort_by_key(|&(_, &rank)| rank);

        let mut file = b"GGUF".to_vec();
        file.extend_from_slice(&3u32.to_le_bytes());
        file.extend_from_slice(&0u64.to_le_bytes());
        file.extend_from_slice(&8u64.to_le_bytes());
        key(&mut file, "tokenizer.ggml.model", 8);
        string(&mut file, b"gpt2");
        key(&mut file, "tokenizer.ggml.pre", 8);
        string(&mut file, b"inkling2");
        array(&mut file, "tokenizer.ggml.tokens", 8, small.texts.len());
        for text in &small.texts {
            string(&mut file, text);
        }
        array(&mut file, "tokenizer.ggml.token_type", 5, small.types.len());
        for &kind in &small.types {
            file.extend_from_slice(&(kind as i32).to_le_bytes());
        }
        array(&mut file, "tokenizer.ggml.merges", 8, merges.len());
        for (merge, _) in &merges {
            string(&mut file, merge);
        }
        key(&mut file, "tokenizer.ggml.eos_token_id", 4);
        file.extend_from_slice(&262u32.to_le_bytes());
        key(&mut file, "tokenizer.ggml.padding_token_id", 4);
        file.extend_from_slice(&263u32.to_le_bytes());
        key(&mut file, "tokenizer.ggml.add_bos_token", 7);
        file.push(0);

        let dir = std::env::temp_dir().join(format!("llisp-tokenizer-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("vocab.gguf");
        fs::write(&path, &file).unwrap();
        let loaded = Tokenizer::open(&path);
        let gguf = Gguf::open(&path).unwrap();
        let missing = gguf.string_array("tokenizer.ggml.nothing");
        let not_strings = gguf.string_array("tokenizer.ggml.token_type");
        let not_integers = gguf.integer_array("tokenizer.ggml.tokens");
        let not_an_array = gguf.integer_array("tokenizer.ggml.pre");
        let types = gguf.integer_array("tokenizer.ggml.token_type");
        let _ = fs::remove_dir_all(&dir);

        assert!(matches!(missing, Ok(None)));
        assert!(not_strings.is_err() && not_integers.is_err() && not_an_array.is_err());
        assert_eq!(types.unwrap().unwrap(), small.types);
        let loaded = loaded.unwrap();
        assert_eq!(loaded.texts, small.texts);
        assert_eq!(loaded.ranks, small.ranks);
        assert_eq!(
            (loaded.eos(), loaded.eot(), loaded.pad()),
            (Some(262), None, Some(263))
        );
        for text in ["abcd", "  a<|end|>bcbc xyz", "<|end_of_it|>\n"] {
            assert_eq!(loaded.tokenize(text, true), small.tokenize(text, true));
        }
    }

    /// The model's vocabulary, as far as it can be stated without the
    /// reference: sizes and the ids everything else is built on.
    #[test]
    fn the_models_vocabulary() {
        let Some(t) = model("the_models_vocabulary") else {
            return;
        };
        assert_eq!(t.len(), 200_058);
        assert_eq!(t.specials.len(), 60);
        assert_eq!(t.eos(), Some(200_006));
        assert_eq!(t.eot(), Some(200_006));
        assert_eq!(t.pad(), Some(199_999));
        assert_eq!(t.bos(), None);
        assert_eq!(t.linefeed(), Some(198));
        assert_eq!(t.eog_ids(), [199_999, 200_006]);
        assert!(t.is_eog(200_006) && t.is_eog(199_999) && !t.is_eog(200_010));
        for (text, id) in [
            ("<|endoftext|>", 199_999),
            ("<|message_user|>", 200_000),
            ("<|message_model|>", 200_001),
            ("<|message_system|>", 200_002),
            ("<|message_tool|>", 200_003),
            ("<|content_text|>", 200_004),
            ("<|content_image|>", 200_005),
            ("<|content_model_end_sampling|>", 200_006),
            ("<|content_thinking|>", 200_008),
            ("<|end_message|>", 200_010),
            ("<|content_invoke_tool_json|>", 200_049),
            ("<|unused_200054|>", 200_054),
            ("<|content_invoke_tool_text|>", 200_057),
        ] {
            assert_eq!(t.special(text), Some(id), "{text}");
            assert_eq!(t.token_to_piece(id), text.as_bytes());
            assert_eq!(t.token_to_text(id), b"");
            assert!(t.is_control(id));
            assert_eq!(t.tokenize(text, true), [id]);
        }
        assert_eq!(t.special("Hello"), None);
        assert_eq!(t.tokenize(" ", false), [220]);
        assert!(t.tokenize("", true).is_empty());
    }

    /// Cases the reference tokenized, kept in the repository: a sample of
    /// the full set, every kind of text in it.
    #[test]
    fn matches_the_reference_on_the_kept_cases() {
        let Some(t) = model("matches_the_reference_on_the_kept_cases") else {
            return;
        };
        let (cases, tokens) =
            check_cases(&t, include_str!("../tests/fixtures/tokenizer/cases.jsonl"));
        assert!(cases >= 100, "only {cases} cases in the fixture");
        println!("kept cases: {cases} cases, {tokens} tokens, all as the reference");
    }

    /// Everything the reference wrote out: every case's ids and both
    /// detokenizations, every word split, every token's piece and flags.
    #[test]
    fn matches_the_reference_on_everything() {
        let test = "matches_the_reference_on_everything";
        let Some(dir) = parity(test) else {
            return;
        };
        let Some(t) = model(test) else {
            return;
        };
        let read = |name: &str| {
            fs::read_to_string(dir.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
        };

        let started = Instant::now();
        let (cases, tokens) = check_cases(&t, &read("corpus.jsonl"));
        println!(
            "corpus: {cases} cases, {tokens} tokens, all as the reference, in {:?}",
            started.elapsed()
        );
        assert!(cases >= 4000, "only {cases} cases in the corpus");

        let mut splits = 0;
        for line in read("splits.jsonl").lines() {
            let text = hex(field(line, "hex"));
            assert_eq!(
                split::words(&text),
                strings(line, "words"),
                "split of {}",
                field(line, "hex")
            );
            splits += 1;
        }
        println!("splits: {splits} texts cut into words as the reference cuts them");

        // One line per id: the piece with special tokens shown, the piece
        // with them hidden (`-` when empty), attributes, whether it ends
        // generation, whether it is a control token.
        let vocab = read("vocab.txt");
        let mut lines = vocab.lines();
        let header = lines.next().unwrap();
        let id = |value: Option<u32>| value.map_or(-1, i64::from);
        let expected = format!(
            "# n={} bos={} eos={} eot={} pad={} nl={} sep=-1 add_bos=0 add_eos=0",
            t.len(),
            id(t.bos()),
            id(t.eos()),
            id(t.eot()),
            id(t.pad()),
            id(t.linefeed()),
        );
        assert_eq!(header, expected);
        let mut pieces = 0;
        for (id, line) in lines.enumerate() {
            let id = id as u32;
            let mut parts = line.split(' ');
            let shown = hex(parts.next().unwrap());
            let hidden = parts.next().unwrap();
            let hidden = if hidden == "-" {
                Vec::new()
            } else {
                hex(hidden)
            };
            let _attributes = parts.next().unwrap();
            let eog = parts.next().unwrap() == "1";
            let control = parts.next().unwrap() == "1";
            assert_eq!(t.token_to_piece(id), shown, "piece of {id}");
            assert_eq!(t.token_to_text(id), hidden, "text of {id}");
            assert_eq!(t.is_eog(id), eog, "is_eog({id})");
            assert_eq!(t.is_control(id), control, "is_control({id})");
            pieces += 1;
        }
        assert_eq!(pieces, t.len());
        println!("vocabulary: {pieces} pieces and flags as the reference has them");
    }

    /// A prompt of several thousand tokens should take milliseconds.
    #[test]
    fn a_long_prompt_is_quick() {
        let Some(t) = model("a_long_prompt_is_quick") else {
            return;
        };
        let text = "The quick brown fox, aged 12345, jumps over the lazy dog's back.\n".repeat(600);
        let started = Instant::now();
        let ids = t.tokenize(&text, true);
        let elapsed = started.elapsed();
        println!(
            "{} bytes to {} tokens in {elapsed:?}",
            text.len(),
            ids.len()
        );
        assert!(ids.len() > 8000);
        assert_eq!(t.detokenize(&ids), text.as_bytes());
        assert!(elapsed.as_secs() < 5, "tokenizing took {elapsed:?}");
    }
}
