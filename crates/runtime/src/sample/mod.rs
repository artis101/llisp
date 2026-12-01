//! Choosing the next token: a grammar that says which tokens may come
//! next, and a sampler that picks one of them from the logits.
//!
//! The grammar side follows llama.cpp at commit
//! `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d` exactly, because "which
//! tokens does this grammar allow here" has one right answer per vocabulary
//! and the reference is the definition of it. [`gbnf`] holds the grammar
//! and its matcher over text. This file ties it to tokens: a
//! [`Constraint`] is a grammar state plus a vocabulary's pieces, and it
//! answers for every token at once.
//!
//! What a token is to the reference's grammar:
//!
//! - Its piece, as bytes. A control token's piece is its literal text
//!   (`<|end_message|>` is fifteen characters), and is matched like any
//!   other text. There is no rule against control tokens.
//! - An end-of-generation token is never matched as text. It is allowed
//!   exactly when the grammar could end here.
//! - A token whose piece is empty or starts with a NUL is never allowed.
//! - A piece that ends inside a UTF-8 character is allowed when the
//!   character could still become one the grammar takes; the unfinished
//!   bytes are carried to the next token.
//!
//! The reference applies a request's grammar to everything the model
//! generates, block headers and thinking included. Whether to do that, or
//! to start the grammar where the answer text starts, is the caller's
//! choice: a constraint only sees the tokens it is given, and it can be
//! cloned, reset and put back cheaply. For a caller that starts it inside
//! a text block, [`Controls::Rejected`] keeps control tokens out, and
//! [`Constraint::with_end_tokens`] lets the block's closing token through
//! wherever the grammar could end.
//!
//! The vocabulary is reached only through [`Vocabulary`], so this module
//! stands alone.

pub mod gbnf;
pub mod sampler;

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex},
};

pub use gbnf::{AcceptError, Grammar, GrammarError, GrammarState};
pub use sampler::{Sampler, SamplerParams};

use gbnf::{Candidates, PartialUtf8, Stack, decode_utf8};

/// What sampling needs to know about a vocabulary.
pub trait Vocabulary {
    /// How many tokens there are. Ids run from 0 to one less.
    fn n_tokens(&self) -> usize;

    /// The bytes a token stands for, with a control token's text written
    /// out (llama.cpp's `token_to_piece` with `special = true`). The bytes
    /// need not be whole UTF-8 characters.
    fn piece(&self, id: u32) -> &[u8];

    /// Whether the token ends generation.
    fn is_eog(&self, id: u32) -> bool;

    /// Whether the token is a control token and not text.
    fn is_control(&self, id: u32) -> bool;
}

/// The model's own tokenizer, as a grammar sees it: pieces with control
/// tokens written out, which is the reference's piece table.
impl Vocabulary for crate::tokenizer::Tokenizer {
    fn n_tokens(&self) -> usize {
        self.len()
    }

    fn piece(&self, id: u32) -> &[u8] {
        self.token_to_piece(id)
    }

    fn is_eog(&self, id: u32) -> bool {
        crate::tokenizer::Tokenizer::is_eog(self, id)
    }

    fn is_control(&self, id: u32) -> bool {
        crate::tokenizer::Tokenizer::is_control(self, id)
    }
}

/// A set of token ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenSet {
    words: Vec<u64>,
    len: usize,
}

impl TokenSet {
    /// The empty set over ids `0..len`.
    pub fn new(len: usize) -> TokenSet {
        TokenSet {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }

    /// How many ids the set ranges over, in it or not.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn contains(&self, id: u32) -> bool {
        let id = id as usize;
        id < self.len && self.words[id / 64] >> (id % 64) & 1 == 1
    }

    pub fn insert(&mut self, id: u32) {
        let id = id as usize;
        assert!(id < self.len, "token {id} is outside the set");
        self.words[id / 64] |= 1 << (id % 64);
    }

    pub fn remove(&mut self, id: u32) {
        let id = id as usize;
        if id < self.len {
            self.words[id / 64] &= !(1 << (id % 64));
        }
    }

    /// How many ids are in the set.
    pub fn count(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// The ids in the set, lowest first.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(at, &word)| {
            let mut rest = word;
            std::iter::from_fn(move || {
                if rest == 0 {
                    return None;
                }
                let bit = rest.trailing_zeros();
                rest &= rest - 1;
                Some((at * 64) as u32 + bit)
            })
        })
    }

    /// The set as a bit per id, eight to a byte, id 0 in the lowest bit of
    /// the first byte.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes: Vec<u8> = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        bytes.truncate(self.len.div_ceil(8));
        bytes
    }

    /// FNV-1a, 64 bits, over [`Self::to_bytes`]. It is how a recorded set
    /// is named in the parity fixtures.
    pub fn hash(&self) -> u64 {
        fnv1a(&self.to_bytes())
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

const EOG: u8 = 1;
const CONTROL: u8 = 2;
/// The piece is empty or starts with a NUL.
const DEAD: u8 = 4;

/// A vocabulary prepared for grammars: every piece, and every piece
/// decoded to code points once. Built once per model and shared.
///
/// The decoding kept here is the one that applies when the token before
/// did not end inside a character, which is nearly always. The other case
/// decodes again from the bytes.
pub struct TokenTable {
    flags: Vec<u8>,
    pieces: Vec<u8>,
    /// Token `id`'s piece is `pieces[piece_starts[id]..piece_starts[id + 1]]`.
    piece_starts: Vec<u32>,
    code_points: Vec<u32>,
    code_point_starts: Vec<u32>,
    partials: Vec<PartialUtf8>,
}

impl TokenTable {
    pub fn new(vocabulary: &(impl Vocabulary + ?Sized)) -> TokenTable {
        let n = vocabulary.n_tokens();
        let mut table = TokenTable {
            flags: Vec::with_capacity(n),
            pieces: Vec::new(),
            piece_starts: Vec::with_capacity(n + 1),
            code_points: Vec::new(),
            code_point_starts: Vec::with_capacity(n),
            partials: Vec::with_capacity(n),
        };
        for id in 0..n as u32 {
            let piece = vocabulary.piece(id);
            let mut flags = 0;
            if vocabulary.is_eog(id) {
                flags |= EOG;
            }
            if vocabulary.is_control(id) {
                flags |= CONTROL;
            }
            if piece.first().is_none_or(|&byte| byte == 0) {
                flags |= DEAD;
            }
            table.flags.push(flags);
            table.piece_starts.push(table.pieces.len() as u32);
            table.pieces.extend_from_slice(piece);
            table.code_point_starts.push(table.code_points.len() as u32);
            let partial = decode_utf8(piece, PartialUtf8::default(), &mut table.code_points);
            table.partials.push(partial);
        }
        table.piece_starts.push(table.pieces.len() as u32);
        table
    }

    pub fn n_tokens(&self) -> usize {
        self.flags.len()
    }

    pub fn piece(&self, id: u32) -> &[u8] {
        let id = id as usize;
        &self.pieces[self.piece_starts[id] as usize..self.piece_starts[id + 1] as usize]
    }

    pub fn is_eog(&self, id: u32) -> bool {
        self.flags[id as usize] & EOG != 0
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.flags[id as usize] & CONTROL != 0
    }
}

/// What a control token is to a grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Controls {
    /// Its literal text, matched like any other piece. This is what the
    /// reference does, and what the parity tests measure.
    #[default]
    Text,
    /// Never allowed, because it is not text. For a caller that runs the
    /// grammar over the inside of a text block and handles the block's
    /// own tokens itself. End-of-generation tokens are still allowed when
    /// the grammar could end.
    Rejected,
}

/// Why a token could not be accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintError {
    /// The token id is not in the vocabulary.
    UnknownToken(u32),
    /// An end-of-generation token where the grammar cannot end. The
    /// reference aborts the process here.
    NotComplete,
    /// A control token under [`Controls::Rejected`].
    ControlToken(u32),
    /// The token's text does not continue the grammar.
    Piece(AcceptError),
}

impl fmt::Display for ConstraintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConstraintError::UnknownToken(id) => write!(f, "token {id} is not in the vocabulary"),
            ConstraintError::NotComplete => {
                write!(f, "end of generation where the grammar cannot end")
            }
            ConstraintError::ControlToken(id) => {
                write!(f, "control token {id} where only text is allowed")
            }
            ConstraintError::Piece(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ConstraintError {}

/// How many masks a constraint and its clones remember. A mask is a bit
/// per token, so this is a few megabytes at most.
const CACHED_MASKS: usize = 128;

type MaskCache = Mutex<HashMap<(Vec<Stack>, PartialUtf8), Arc<TokenSet>>>;

/// A grammar applied to a vocabulary: which tokens may come next, and the
/// step past the one that was chosen.
///
/// Cloning is cheap and gives an independent state, so a caller can try a
/// token and go back. Clones share the masks they have worked out: the
/// mask depends only on the state, and states repeat (every token of a
/// free-text answer leaves the same one), so most masks are computed once.
#[derive(Clone)]
pub struct Constraint {
    table: Arc<TokenTable>,
    state: GrammarState,
    controls: Controls,
    /// Tokens that, like end of generation, are allowed exactly when the
    /// grammar could end, and leave the state as it is. Sorted.
    enders: Arc<[u32]>,
    cache: Arc<MaskCache>,
}

impl Constraint {
    /// A constraint at the start of `grammar`, treating control tokens as
    /// the reference does.
    pub fn new(grammar: Arc<Grammar>, table: Arc<TokenTable>) -> Constraint {
        Constraint::with_controls(grammar, table, Controls::Text)
    }

    pub fn with_controls(
        grammar: Arc<Grammar>,
        table: Arc<TokenTable>,
        controls: Controls,
    ) -> Constraint {
        Constraint {
            table,
            state: GrammarState::new(grammar),
            controls,
            enders: Arc::new([]),
            cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// The same constraint, with `ids` treated as end-of-generation tokens:
    /// allowed exactly when the grammar could end, matched never, and
    /// accepted without moving the state. For a caller that runs the
    /// grammar inside a text block, the block's closing token
    /// (`<|end_message|>`) is one. The remembered masks start afresh.
    pub fn with_end_tokens(mut self, ids: &[u32]) -> Constraint {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        self.enders = ids.into();
        self.cache = Arc::new(Mutex::new(HashMap::new()));
        self
    }

    fn ends(&self, id: u32) -> bool {
        self.table.is_eog(id) || self.enders.binary_search(&id).is_ok()
    }

    /// Back to the start of the grammar. The remembered masks stay.
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// The grammar's state, to keep and later hand to [`Self::set_state`].
    pub fn state(&self) -> &GrammarState {
        &self.state
    }

    /// Puts back a state taken from this constraint or a clone of it.
    pub fn set_state(&mut self, state: GrammarState) {
        assert!(
            Arc::ptr_eq(state.grammar(), self.state.grammar()),
            "a state of another grammar"
        );
        self.state = state;
    }

    /// Whether the grammar could end here, which is when an
    /// end-of-generation token is allowed.
    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }

    pub fn table(&self) -> &Arc<TokenTable> {
        &self.table
    }

    /// The token's verdict from its flags alone, or `None` when its text
    /// has to be matched.
    fn by_flags(&self, id: u32) -> Option<bool> {
        let flags = self.table.flags[id as usize];
        if flags & EOG != 0 || (!self.enders.is_empty() && self.enders.binary_search(&id).is_ok()) {
            Some(self.state.is_complete())
        } else if flags & DEAD != 0 || (flags & CONTROL != 0 && self.controls == Controls::Rejected)
        {
            Some(false)
        } else {
            None
        }
    }

    /// Whether one token may come next. This matches a single piece and
    /// is what to call first when a token is already the favourite; it
    /// always agrees with [`Self::allowed`].
    pub fn allows(&self, id: u32) -> bool {
        if id as usize >= self.table.n_tokens() {
            return false;
        }
        self.by_flags(id)
            .unwrap_or_else(|| self.state.allows(self.table.piece(id)))
    }

    /// Every token that may come next.
    pub fn allowed(&self) -> Arc<TokenSet> {
        let key = self.state.key();
        if let Some(set) = self.cache.lock().expect("mask cache").get(&key) {
            return set.clone();
        }
        let set = Arc::new(self.compute_allowed());
        let mut cache = self.cache.lock().expect("mask cache");
        if cache.len() >= CACHED_MASKS {
            cache.clear();
        }
        cache.insert(key, set.clone());
        set
    }

    fn compute_allowed(&self) -> TokenSet {
        let table = &*self.table;
        let n = table.n_tokens();
        let carry = self.state.partial();

        // Every token is a candidate here, the ones decided by their
        // flags too; their verdicts are overwritten below. That keeps the
        // candidate number equal to the token id.
        let rejects = if carry.n_remain == 0 {
            self.state.reject(&Candidates::new(
                &table.code_points,
                &table.code_point_starts,
                &table.partials,
            ))
        } else {
            // The token before ended inside a character, so every piece
            // decodes differently: it has to continue that character.
            let mut code_points = Vec::with_capacity(table.code_points.len());
            let mut starts = Vec::with_capacity(n);
            let mut partials = Vec::with_capacity(n);
            for id in 0..n as u32 {
                starts.push(code_points.len() as u32);
                partials.push(decode_utf8(table.piece(id), carry, &mut code_points));
            }
            self.state
                .reject(&Candidates::new(&code_points, &starts, &partials))
        };

        let mut set = TokenSet::new(n);
        for word in &mut set.words {
            *word = u64::MAX;
        }
        if !n.is_multiple_of(64) {
            *set.words.last_mut().expect("a word per 64 tokens") = (1 << (n % 64)) - 1;
        }
        for id in rejects {
            set.remove(id);
        }
        for id in 0..n as u32 {
            match self.by_flags(id) {
                Some(true) => set.insert(id),
                Some(false) => set.remove(id),
                None => {}
            }
        }
        set
    }

    /// Masks `logits` in place: every token that may not come next gets
    /// negative infinity. Only the first `n_tokens` logits are looked at;
    /// a model head can be wider than its vocabulary.
    pub fn apply(&self, logits: &mut [f32]) {
        let allowed = self.allowed();
        for (id, logit) in logits.iter_mut().enumerate().take(allowed.len()) {
            if !allowed.contains(id as u32) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Moves past a token that was chosen. An end-of-generation token
    /// changes nothing. A token the mask did not allow is an error and
    /// leaves the state as it was.
    pub fn accept(&mut self, id: u32) -> Result<(), ConstraintError> {
        if id as usize >= self.table.n_tokens() {
            return Err(ConstraintError::UnknownToken(id));
        }
        if self.ends(id) {
            return if self.state.is_complete() {
                Ok(())
            } else {
                Err(ConstraintError::NotComplete)
            };
        }
        if self.controls == Controls::Rejected && self.table.is_control(id) {
            return Err(ConstraintError::ControlToken(id));
        }
        self.state
            .accept(self.table.piece(id))
            .map_err(ConstraintError::Piece)
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::Vocabulary;

    /// A vocabulary held in memory.
    pub struct ListVocabulary {
        pub pieces: Vec<Vec<u8>>,
        /// Bit 0: end of generation. Bit 1: control.
        pub flags: Vec<u8>,
    }

    impl ListVocabulary {
        /// Text tokens from `pieces`, then `<eog>` as the last token.
        pub fn of(pieces: &[&[u8]]) -> ListVocabulary {
            let mut pieces: Vec<Vec<u8>> = pieces.iter().map(|piece| piece.to_vec()).collect();
            let mut flags = vec![0; pieces.len()];
            pieces.push(b"<eog>".to_vec());
            flags.push(3);
            ListVocabulary { pieces, flags }
        }
    }

    impl Vocabulary for ListVocabulary {
        fn n_tokens(&self) -> usize {
            self.pieces.len()
        }
        fn piece(&self, id: u32) -> &[u8] {
            &self.pieces[id as usize]
        }
        fn is_eog(&self, id: u32) -> bool {
            self.flags[id as usize] & 1 != 0
        }
        fn is_control(&self, id: u32) -> bool {
            self.flags[id as usize] & 2 != 0
        }
    }
}

#[cfg(test)]
mod tests {
    //! Parity with the reference. The ground truth was recorded by a small
    //! C++ tool linked against libllama at the commit named above: it
    //! loads the model's vocabulary only, builds
    //! `llama_sampler_init_grammar(vocab, gbnf, "root")`, and for each
    //! case applies the sampler to all 200,058 tokens with equal logits
    //! before the first token and after each accepted one, recording which
    //! survive.
    //!
    //! `tests/fixtures/grammar/` holds the cases, a sample of the
    //! vocabulary and each recorded set cut down to that sample, which is
    //! exact because a token's verdict does not depend on the other
    //! candidates. With `LLISP_PARITY_DIR` set, the same cases run against
    //! the whole vocabulary and the whole recorded sets.

    use super::testing::ListVocabulary;
    use super::*;
    use std::{collections::HashMap, path::PathBuf};

    fn unhex(hex: &str) -> Vec<u8> {
        if hex == "-" {
            return Vec::new();
        }
        (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
            .collect()
    }

    enum Event {
        /// The reference's allowed set here: its place in the recording,
        /// its size and its hash, over the whole vocabulary.
        Probe {
            index: usize,
            count: usize,
            hash: u64,
        },
        Accept(u32),
        /// The next token of the case's text is one the reference's mask
        /// does not allow; the case stops.
        Reject(u32),
    }

    struct Case {
        name: String,
        gbnf: Vec<u8>,
        /// The reference refused the grammar.
        fail: bool,
        events: Vec<Event>,
    }

    fn parse_cases(text: &str) -> (usize, Vec<Case>) {
        let mut n_vocab = 0;
        let mut cases: Vec<Case> = Vec::new();
        for line in text.lines() {
            let mut words = line.split(' ');
            let word = words.next().unwrap_or("");
            let mut next = || words.next().expect("a field");
            match word {
                "vocab" => n_vocab = next().parse().unwrap(),
                "case" => cases.push(Case {
                    name: next().to_string(),
                    gbnf: Vec::new(),
                    fail: false,
                    events: Vec::new(),
                }),
                "gbnf" => {
                    // `=`: the grammar of the case before, which is how the
                    // committed fixture leaves out repeats.
                    let text = next();
                    let gbnf = if text == "=" {
                        cases[cases.len() - 2].gbnf.clone()
                    } else {
                        unhex(text)
                    };
                    cases.last_mut().unwrap().gbnf = gbnf;
                }
                "fail" => cases.last_mut().unwrap().fail = true,
                "probe" => {
                    let event = Event::Probe {
                        index: next().parse().unwrap(),
                        count: next().parse().unwrap(),
                        hash: u64::from_str_radix(next(), 16).unwrap(),
                    };
                    cases.last_mut().unwrap().events.push(event);
                }
                "accept" => {
                    let id = next().parse().unwrap();
                    cases.last_mut().unwrap().events.push(Event::Accept(id));
                }
                "reject" => {
                    let id = next().parse().unwrap();
                    cases.last_mut().unwrap().events.push(Event::Reject(id));
                }
                "end" | "" => {}
                other => panic!("unknown line in cases: {other}"),
            }
        }
        (n_vocab, cases)
    }

    /// The recording as the fixture keeps it: a grammar line equal to the
    /// one before is written `gbnf =`.
    fn compact(truth: &str) -> String {
        let mut last = "";
        let mut out = Vec::new();
        for line in truth.split('\n') {
            if line.starts_with("gbnf ") {
                if line == last {
                    out.push("gbnf =");
                    continue;
                }
                last = line;
            }
            out.push(line);
        }
        out.join("\n")
    }

    fn fixtures() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/grammar")
    }

    #[derive(Default)]
    struct Tally {
        cases: usize,
        refused: usize,
        probes: usize,
        accepts: usize,
        rejects: usize,
        verdicts: usize,
    }

    /// Runs every case. `index_of` turns a recorded token id into this
    /// vocabulary's index, and `check` is given each probe's computed set.
    /// Along the way the one-token path and the slow recursive matcher
    /// are held to the same answers as the mask: for every `stride`-th
    /// token.
    fn run_cases(
        cases: &[Case],
        table: &Arc<TokenTable>,
        index_of: &dyn Fn(u32) -> u32,
        stride: usize,
        check: &mut dyn FnMut(&Case, usize, usize, u64, &TokenSet),
    ) -> Tally {
        let mut tally = Tally::default();
        for case in cases {
            tally.cases += 1;
            let parsed = Grammar::parse_with_root(&case.gbnf, "root");
            if case.fail {
                assert!(parsed.is_err(), "{}: the reference refuses this", case.name);
                tally.refused += 1;
                continue;
            }
            let grammar = match parsed {
                Ok(grammar) => Arc::new(grammar),
                Err(error) => panic!("{}: {error}", case.name),
            };
            let mut constraint = Constraint::new(grammar, table.clone());
            let start = constraint.state().clone();
            for event in &case.events {
                match *event {
                    Event::Probe { index, count, hash } => {
                        let set = constraint.allowed();
                        check(case, index, count, hash, &set);
                        for id in (0..table.n_tokens() as u32).step_by(stride) {
                            let one = constraint.allows(id);
                            assert_eq!(set.contains(id), one, "{}: token {id}", case.name);
                            if !table.is_eog(id) {
                                let slow = constraint.state().allows_slowly(table.piece(id));
                                assert_eq!(slow, one, "{}: token {id} (slow)", case.name);
                            }
                            tally.verdicts += 1;
                        }
                        tally.probes += 1;
                    }
                    Event::Accept(id) => {
                        let id = index_of(id);
                        assert!(constraint.allows(id), "{}: accept {id}", case.name);
                        constraint.accept(id).unwrap();
                        tally.accepts += 1;
                    }
                    Event::Reject(id) => {
                        let id = index_of(id);
                        assert!(!constraint.allows(id), "{}: reject {id}", case.name);
                        assert!(!constraint.allowed().contains(id));
                        tally.rejects += 1;
                    }
                }
            }
            // Reset gives the first state back, and its mask with it.
            constraint.reset();
            assert_eq!(*constraint.state(), start, "{}", case.name);
        }
        tally
    }

    /// The grammar llisp's engine crate writes for these capability names.
    fn llisp_grammar(names: &[&str]) -> String {
        let specs: Vec<llisp_core::CapabilitySpec> = names
            .iter()
            .map(|name| llisp_core::CapabilitySpec {
                id: llisp_core::CapId::new(name, 1),
                summary: String::new(),
                args: Default::default(),
                result: Default::default(),
                effects: Vec::new(),
                cost: Default::default(),
            })
            .collect();
        let refs: Vec<&llisp_core::CapabilitySpec> = specs.iter().collect();
        llisp_engine::Grammar::for_capabilities(&refs).gbnf
    }

    const FIVE: [&str; 5] = [
        "notes.append",
        "camera.list",
        "camera.snapshot",
        "timer.set",
        "web.search",
    ];

    /// The answer-only grammar is recorded as llisp writes it today. The
    /// recordings with calls were made when a call's arguments were any
    /// object; they still test the sampler against the reference, and
    /// `arguments_are_held_to_the_schema` tests the grammars written now.
    #[test]
    fn the_recorded_cases_use_the_grammars_llisp_generates() {
        let (_, cases) =
            parse_cases(&std::fs::read_to_string(fixtures().join("cases.txt")).unwrap());
        let mut seen = [0; 3];
        for case in &cases {
            let which = if case.name.starts_with("llisp0-") {
                assert_eq!(
                    String::from_utf8_lossy(&case.gbnf),
                    llisp_grammar(&[]),
                    "{}",
                    case.name
                );
                0
            } else if case.name.starts_with("llisp1-") {
                1
            } else if case.name.starts_with("llisp5-") {
                2
            } else {
                continue;
            };
            seen[which] += 1;
        }
        assert!(seen.iter().all(|&n| n > 0), "{seen:?}");
        // Every call grammar llisp writes now is one the sampler takes.
        for names in [&FIVE[..1], &FIVE[..]] {
            Grammar::parse(&llisp_grammar(names)).unwrap();
        }
    }

    /// A call under the grammar llisp writes from a schema: only the
    /// shapes the schema allows can be written at all.
    #[test]
    fn arguments_are_held_to_the_schema() {
        let spec = llisp_core::CapabilitySpec {
            id: llisp_core::CapId::new("image.zoom", 1),
            summary: String::new(),
            args: serde_json::json!({
                "type": "object",
                "properties": {
                    "image": { "type": "string" },
                    "sectors": { "type": "string", "pattern": "^[A-F][1-6]( [A-F][1-6])?$" },
                    "shape": { "type": "string", "enum": ["rect", "arrow"] },
                    "label": { "type": "string" },
                },
                "required": ["image", "sectors", "shape"],
            }),
            result: Default::default(),
            effects: Vec::new(),
            cost: Default::default(),
        };
        let gbnf = llisp_engine::Grammar::for_capabilities(&[&spec]).gbnf;
        let grammar = Arc::new(Grammar::parse(&gbnf).unwrap());
        let takes = |text: &str| {
            let mut state = gbnf::GrammarState::new(grammar.clone());
            state.accept(text.as_bytes()).is_ok() && state.is_complete()
        };
        let call = |args: &str| format!(r#"{{"capability":"image.zoom","args":{args}}}"#);
        assert!(takes(&call(r#"{"image": "ab12", "sectors": "B3", "shape": "rect"}"#)));
        assert!(takes(&call(r#"{"image":"ab12","sectors":"A1 D4","shape":"arrow","label":"dog"}"#)));
        for bad in [
            r#"{"image": "ab12", "sectors": "A1 B1 C1", "shape": "rect"}"#,
            r#"{"image": "ab12", "sectors": "G1", "shape": "rect"}"#,
            r#"{"image": "ab12", "sectors": "a1", "shape": "rect"}"#,
            r#"{"image": "ab12", "sectors": "B3", "shape": "star"}"#,
            r#"{"image": "ab12", "sectors": "B3"}"#,
            r#"{"image": "ab12", "sectors": "B3", "shape": "rect", "x": 1}"#,
        ] {
            assert!(!takes(&call(bad)), "{bad}");
        }
        // An answer is still an answer.
        assert!(takes("The kitchen is empty."));
    }

    #[test]
    fn the_sampled_vocabulary_gets_the_reference_s_masks() {
        let dir = fixtures();
        let (_, cases) = parse_cases(&std::fs::read_to_string(dir.join("cases.txt")).unwrap());

        // vocab.txt: `<id> <flags> <piece in hex>` per sampled token.
        let mut vocabulary = ListVocabulary {
            pieces: Vec::new(),
            flags: Vec::new(),
        };
        let mut index: HashMap<u32, u32> = HashMap::new();
        for line in std::fs::read_to_string(dir.join("vocab.txt"))
            .unwrap()
            .lines()
        {
            let mut words = line.split(' ');
            let id: u32 = words.next().unwrap().parse().unwrap();
            index.insert(id, vocabulary.pieces.len() as u32);
            vocabulary
                .flags
                .push(words.next().unwrap().parse().unwrap());
            vocabulary.pieces.push(unhex(words.next().unwrap()));
        }
        let table = Arc::new(TokenTable::new(&vocabulary));

        // sets.txt: `<hash of the whole set> <the set over the sample, hex>`.
        let mut sets: HashMap<u64, Vec<u8>> = HashMap::new();
        for line in std::fs::read_to_string(dir.join("sets.txt"))
            .unwrap()
            .lines()
        {
            let (hash, bits) = line.split_once(' ').unwrap();
            sets.insert(u64::from_str_radix(hash, 16).unwrap(), unhex(bits));
        }

        let mut wrong = Vec::new();
        let tally = run_cases(
            &cases,
            &table,
            &|id| index[&id],
            1,
            &mut |case, probe, _, hash, set| {
                if set.to_bytes() != sets[&hash] {
                    wrong.push(format!("{} probe {probe}", case.name));
                }
            },
        );
        assert!(
            wrong.is_empty(),
            "masks differ from the reference: {wrong:?}"
        );
        assert!(tally.probes > 100 && tally.refused > 5 && tally.rejects > 5);
        println!(
            "fixtures: {} cases ({} refused grammars), {} probes over {} sampled tokens, \
             {} accepts, {} rejected continuations, {} token verdicts cross-checked",
            tally.cases,
            tally.refused,
            tally.probes,
            table.n_tokens(),
            tally.accepts,
            tally.rejects,
            tally.verdicts,
        );
    }

    /// The reference's own piece table, as the ground-truth tool dumped
    /// it: `LLVOCAB1`, a `u32` count, then per token a flags byte, a `u16`
    /// length and the bytes.
    fn dumped_vocabulary(bytes: &[u8]) -> ListVocabulary {
        assert_eq!(&bytes[..8], b"LLVOCAB1");
        let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let mut vocabulary = ListVocabulary {
            pieces: Vec::with_capacity(n),
            flags: Vec::with_capacity(n),
        };
        let mut at = 12;
        for _ in 0..n {
            let len = usize::from(u16::from_le_bytes([bytes[at + 1], bytes[at + 2]]));
            vocabulary.flags.push(bytes[at]);
            vocabulary.pieces.push(bytes[at + 3..at + 3 + len].to_vec());
            at += 3 + len;
        }
        assert_eq!(at, bytes.len());
        vocabulary
    }

    #[test]
    fn the_whole_vocabulary_gets_the_reference_s_masks() {
        let Some(parity) = std::env::var_os("LLISP_PARITY_DIR") else {
            println!("skipped: LLISP_PARITY_DIR not set");
            return;
        };
        let dir = PathBuf::from(parity).join("grammar");
        let truth = std::fs::read_to_string(dir.join("truth.txt")).unwrap();
        // The committed cases are this recording; a new recording means
        // new fixtures.
        let committed = std::fs::read_to_string(fixtures().join("cases.txt")).unwrap();
        assert!(
            compact(&truth) == committed,
            "the fixtures are not this recording"
        );
        let (n_vocab, cases) = parse_cases(&truth);

        let vocabulary = dumped_vocabulary(&std::fs::read(dir.join("vocab.bin")).unwrap());
        assert_eq!(vocabulary.n_tokens(), n_vocab);
        match std::env::var_os("LLISP_MODEL") {
            Some(model) => {
                // The project's tokenizer must give the grammar exactly
                // the reference's piece table and flags.
                let tokenizer = crate::tokenizer::Tokenizer::open(model).unwrap();
                assert_eq!(Vocabulary::n_tokens(&tokenizer), n_vocab);
                let differ: Vec<u32> = (0..n_vocab as u32)
                    .filter(|&id| {
                        Vocabulary::piece(&tokenizer, id) != vocabulary.piece(id)
                            || Vocabulary::is_eog(&tokenizer, id) != vocabulary.is_eog(id)
                            || Vocabulary::is_control(&tokenizer, id) != vocabulary.is_control(id)
                    })
                    .collect();
                assert!(
                    differ.is_empty(),
                    "{} tokens differ from the reference's piece table, first {:?}",
                    differ.len(),
                    &differ[..differ.len().min(10)]
                );
                println!("the tokenizer's {n_vocab} pieces and flags equal the reference's");
            }
            None => println!("LLISP_MODEL not set: the model file was not looked at"),
        }
        let table = Arc::new(TokenTable::new(&vocabulary));

        let recorded = std::fs::read(dir.join("sets.bin")).unwrap();
        let set_bytes = n_vocab.div_ceil(8);
        let mut wrong = Vec::new();
        let mut tokens_wrong = 0usize;
        let mut slowest = std::time::Duration::ZERO;
        let mut total = std::time::Duration::ZERO;
        let tally = run_cases(
            &cases,
            &table,
            &|id| id,
            41,
            &mut |case, probe, count, hash, set| {
                let bytes = set.to_bytes();
                let expected = &recorded[probe * set_bytes..(probe + 1) * set_bytes];
                if bytes != expected || set.count() != count || set.hash() != hash {
                    tokens_wrong += bytes
                        .iter()
                        .zip(expected)
                        .map(|(a, b)| (a ^ b).count_ones() as usize)
                        .sum::<usize>();
                    wrong.push(format!("{} probe {probe}", case.name));
                }
            },
        );
        assert!(
            wrong.is_empty(),
            "{} probes and {tokens_wrong} token verdicts differ from the reference: {wrong:?}",
            wrong.len()
        );

        // How long a mask over the whole vocabulary takes, uncached.
        for case in cases.iter().filter(|case| !case.fail) {
            let grammar = Arc::new(Grammar::parse_with_root(&case.gbnf, "root").unwrap());
            let mut constraint = Constraint::new(grammar, table.clone());
            for event in &case.events {
                if let Event::Accept(id) = *event {
                    constraint.accept(id).unwrap();
                    let clock = std::time::Instant::now();
                    let set = constraint.compute_allowed();
                    let took = clock.elapsed();
                    assert!(set.len() == n_vocab);
                    slowest = slowest.max(took);
                    total += took;
                }
            }
        }
        println!(
            "parity: {} cases ({} refused grammars), {} probes x {} tokens all equal to the \
             reference, {} accepts, {} rejected continuations, {} verdicts cross-checked; \
             uncached mask mean {:?}, slowest {:?}",
            tally.cases,
            tally.refused,
            tally.probes,
            n_vocab,
            tally.accepts,
            tally.rejects,
            tally.verdicts,
            total / tally.accepts.max(1) as u32,
            slowest,
        );
    }

    #[test]
    fn end_of_generation_empty_pieces_and_control_tokens() {
        let mut vocabulary = ListVocabulary::of(&[b"a", b"b", b"", b"\0a", b"<|x|>", b"ab"]);
        vocabulary.flags[4] = 2;
        let (a, b, empty, nul, control, ab, eog) = (0, 1, 2, 3, 4, 5, 6);
        let table = Arc::new(TokenTable::new(&vocabulary));
        let ids = |set: &TokenSet| set.iter().collect::<Vec<u32>>();

        // The reference's way: a control token is its text.
        let grammar = Arc::new(Grammar::parse("root ::= \"a\" (\"<|x|>\" | \"b\")?").unwrap());
        let mut constraint = Constraint::new(grammar.clone(), table.clone());
        assert_eq!(ids(&constraint.allowed()), [a, ab]);
        assert_eq!(constraint.accept(eog), Err(ConstraintError::NotComplete));
        assert_eq!(
            constraint.accept(b),
            Err(ConstraintError::Piece(AcceptError::NoMatch))
        );
        assert_eq!(
            constraint.accept(99),
            Err(ConstraintError::UnknownToken(99))
        );
        constraint.accept(a).unwrap();
        assert_eq!(ids(&constraint.allowed()), [b, control, eog]);
        assert!(!constraint.allows(empty) && !constraint.allows(nul));
        let kept = constraint.state().clone();
        constraint.accept(control).unwrap();
        assert_eq!(ids(&constraint.allowed()), [eog]);
        // End of generation leaves the state where it is.
        constraint.accept(eog).unwrap();
        assert_eq!(ids(&constraint.allowed()), [eog]);
        constraint.set_state(kept);
        assert_eq!(ids(&constraint.allowed()), [b, control, eog]);

        // A wider logit row is masked only over the vocabulary.
        let mut logits = [0.5f32; 9];
        constraint.apply(&mut logits);
        let open: Vec<usize> = (0..9).filter(|&i| logits[i] == 0.5).collect();
        assert_eq!(open, [1, 4, 6, 7, 8]);

        // The other way: a control token is not text.
        let mut constraint =
            Constraint::with_controls(grammar.clone(), table.clone(), Controls::Rejected);
        constraint.accept(a).unwrap();
        assert_eq!(ids(&constraint.allowed()), [b, eog]);
        assert!(!constraint.allows(control));
        assert_eq!(
            constraint.accept(control),
            Err(ConstraintError::ControlToken(control))
        );

        // A block's closing token can be made to end the grammar too: it
        // is allowed exactly where end of generation is, and moves nothing.
        let mut constraint = Constraint::with_controls(grammar, table, Controls::Rejected)
            .with_end_tokens(&[control]);
        assert_eq!(ids(&constraint.allowed()), [a, ab]);
        assert_eq!(
            constraint.accept(control),
            Err(ConstraintError::NotComplete)
        );
        constraint.accept(a).unwrap();
        assert_eq!(ids(&constraint.allowed()), [b, control, eog]);
        let before = constraint.state().clone();
        constraint.accept(control).unwrap();
        assert_eq!(*constraint.state(), before);
    }

    #[test]
    fn clones_go_their_own_way_and_share_masks() {
        let vocabulary = ListVocabulary::of(&[b"a", b"b", b"\xe2", b"\x98\x83", b"c"]);
        let table = Arc::new(TokenTable::new(&vocabulary));
        let grammar = Arc::new(Grammar::parse("root ::= [ab\\u2603]*").unwrap());
        let mut one = Constraint::new(grammar, table);
        let first = one.allowed();
        let mut two = one.clone();
        two.accept(2).unwrap();
        // Inside a character only its continuation may follow. Accepting
        // a piece drops every stack that was already at the end, whether
        // or not the piece held a whole character, so end of generation is
        // refused too (as in the reference's `llama_grammar_accept_token`).
        assert!(!two.is_complete());
        assert_eq!(two.allowed().iter().collect::<Vec<_>>(), [3]);
        assert!(Arc::ptr_eq(&first, &one.allowed()));
        one.accept(0).unwrap();
        assert!(
            Arc::ptr_eq(&first, &one.allowed()),
            "the same state, the same mask"
        );
        two.accept(3).unwrap();
        assert!(Arc::ptr_eq(&first, &two.allowed()));
        assert_eq!(first.iter().collect::<Vec<_>>(), [0, 1, 2, 5]);
        assert_eq!(first.count(), 4);
        assert_eq!(first.to_bytes(), [0b10_0111]);
    }
}
