//! GBNF grammars: the parser and the pushdown matcher.
//!
//! This is a port of `src/llama-grammar.cpp` from llama.cpp at commit
//! `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`, kept close to the C++ on
//! purpose. Which tokens a grammar allows is decided by details that are
//! easy to get almost right (how a repetition is rewritten, what an
//! unfinished UTF-8 sequence may still become, where a rule ends), so the
//! rules are stored the way the reference stores them and walked the way
//! the reference walks them, and the parity tests in [`super`] compare the
//! outcome over the whole vocabulary.
//!
//! A grammar is a list of rules. A rule is a flat run of [`Element`]s: its
//! alternates one after another, separated by `Alt` and closed by `End`.
//! Matching keeps a set of stacks. A stack is the list of places the parse
//! must return to, innermost last, and every stack either is empty (the
//! grammar may end here) or has a character terminal on top.
//!
//! Left out, each with a clear error or a note where it matters:
//!
//! - Token terminals (`<name>`, `<[id]>`, `!<...>`). The parser refuses
//!   them. Nothing llisp generates uses them, and `<name>` needs the
//!   tokenizer.
//! - Lazy grammars and triggers. A caller that wants the grammar to start
//!   late starts feeding it late.
//! - The reference's left factoring of rules with four or more alternates.
//!   It rewrites `"ab1" | "ab2" | ...` as a shared prefix and a choice,
//!   which changes how many stacks are alive and not which strings match,
//!   so no mask depends on it.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::Arc,
};

/// The reference's `MAX_REPETITION_THRESHOLD`.
const MAX_REPETITION: u64 = 2000;

/// The reference's `GRAMMAR_RECURSIVE_LIMIT`: how deep groups may nest, and
/// how long a chain of leftmost rule references may be.
const RECURSIVE_LIMIT: u32 = 256;

/// What an [`Element`] is. The names and the order are `llama_gretype`'s,
/// without the four token kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// End of a rule.
    End,
    /// Start of the rule's next alternate.
    Alt,
    /// A reference to rule `value`.
    RuleRef,
    /// The code point `value`: a character of a literal, or the first
    /// member of a class.
    Char,
    /// The first member of a negated class.
    CharNot,
    /// Makes the element before it a range that ends, inclusive, at `value`.
    CharRngUpper,
    /// A further member of the class the last `Char` or `CharNot` opened.
    CharAlt,
    /// `.`, any code point.
    CharAny,
}

/// One element of a rule: a kind and a code point or rule number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Element {
    pub kind: Kind,
    pub value: u32,
}

const fn el(kind: Kind, value: u32) -> Element {
    Element { kind, value }
}

/// Why a grammar was refused. The reference reports all of these as one
/// "failed to parse grammar"; the text here is for the person reading a log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarError {
    /// The text is not GBNF. The message is the reference's own, without
    /// the echo of the remaining input.
    Syntax(String),
    /// A construct the reference accepts and this port does not.
    Unsupported(&'static str),
    /// The text holds no rule at all.
    Empty,
    /// There is no rule with the start symbol's name.
    NoRoot(String),
    /// A rule can reach itself without consuming a character first, which
    /// would make the matcher loop for ever.
    LeftRecursion { rule: usize },
}

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GrammarError::Syntax(why) => write!(f, "failed to parse grammar: {why}"),
            GrammarError::Unsupported(what) => {
                write!(f, "failed to parse grammar: {what} is not supported")
            }
            GrammarError::Empty => write!(f, "failed to parse grammar: no rules"),
            GrammarError::NoRoot(root) => {
                write!(f, "failed to parse grammar: no '{root}' symbol")
            }
            GrammarError::LeftRecursion { rule } => {
                write!(f, "failed to parse grammar: left recursion at rule {rule}")
            }
        }
    }
}

impl std::error::Error for GrammarError {}

fn syntax<T>(why: impl Into<String>) -> Result<T, GrammarError> {
    Err(GrammarError::Syntax(why.into()))
}

fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

/// A rule name's characters. No underscore: the reference keeps `_` for
/// the names it makes up.
fn is_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'-'
}

fn is_end_of_sequence(element: Element) -> bool {
    matches!(element.kind, Kind::End | Kind::Alt)
}

/// The parser. It reads the text as the reference does, as a C string, so
/// `at` gives 0 at and past the end and a NUL in the text ends it.
struct Parser<'a> {
    src: &'a [u8],
    /// Every name and its number, the reference's `symbol_ids`. A name's
    /// number is how many names there were when it was first seen, whether
    /// it was first defined or first referenced. A map, because a grammar
    /// with long repetitions makes up tens of thousands of names.
    symbols: HashMap<String, u32>,
    rules: Vec<Vec<Element>>,
}

impl<'a> Parser<'a> {
    fn new(text: &'a [u8]) -> Self {
        let end = text.iter().position(|&b| b == 0).unwrap_or(text.len());
        Parser {
            src: &text[..end],
            symbols: HashMap::new(),
            rules: Vec::new(),
        }
    }

    fn at(&self, pos: usize) -> u8 {
        self.src.get(pos).copied().unwrap_or(0)
    }

    fn lookup(&self, name: &str) -> Option<u32> {
        self.symbols.get(name).copied()
    }

    /// `get_symbol_id`: the name's number, a new one on first sight.
    fn symbol_id(&mut self, name: &str) -> u32 {
        if let Some(id) = self.lookup(name) {
            return id;
        }
        let id = self.symbols.len() as u32;
        self.symbols.insert(name.to_string(), id);
        id
    }

    /// `generate_symbol_id`: a fresh rule named after the rule it serves.
    /// Should the made-up name exist already it is pointed at the new
    /// number and the count of names does not grow, as in the reference's
    /// `symbol_ids[name] = next_id`.
    fn generate_symbol_id(&mut self, base: &str) -> u32 {
        let id = self.symbols.len() as u32;
        let name = format!("{base}_{id}");
        self.symbols.insert(name, id);
        id
    }

    /// A later definition of a rule replaces an earlier one.
    fn add_rule(&mut self, id: u32, rule: Vec<Element>) {
        let id = id as usize;
        if self.rules.len() <= id {
            self.rules.resize(id + 1, Vec::new());
        }
        self.rules[id] = rule;
    }

    /// Skips blanks and `#` comments, and line ends only when asked to. A
    /// rule ends at a line end, so they are skipped only inside
    /// parentheses and between rules.
    fn space(&self, mut pos: usize, newline_ok: bool) -> usize {
        loop {
            match self.at(pos) {
                b' ' | b'\t' => pos += 1,
                b'#' => {
                    while !matches!(self.at(pos), 0 | b'\r' | b'\n') {
                        pos += 1;
                    }
                }
                b'\r' | b'\n' if newline_ok => pos += 1,
                _ => return pos,
            }
        }
    }

    fn name(&self, src: usize) -> Result<usize, GrammarError> {
        let mut pos = src;
        while is_word(self.at(pos)) {
            pos += 1;
        }
        if pos == src {
            return syntax("expecting name");
        }
        Ok(pos)
    }

    fn int(&self, src: usize) -> Result<(u64, usize), GrammarError> {
        let mut pos = src;
        while is_digit(self.at(pos)) {
            pos += 1;
        }
        if pos == src {
            return syntax("expecting integer");
        }
        // The reference uses `std::stoull`, which throws on overflow.
        std::str::from_utf8(&self.src[src..pos])
            .ok()
            .and_then(|digits| digits.parse::<u64>().ok())
            .map(|value| (value, pos))
            .ok_or_else(|| GrammarError::Syntax("integer out of range".to_string()))
    }

    /// Exactly `size` hex digits.
    fn hex(&self, src: usize, size: usize) -> Result<(u32, usize), GrammarError> {
        let mut pos = src;
        let mut value: u32 = 0;
        while pos < src + size {
            let digit = match self.at(pos) {
                c @ b'a'..=b'f' => c - b'a' + 10,
                c @ b'A'..=b'F' => c - b'A' + 10,
                c @ b'0'..=b'9' => c - b'0',
                _ => break,
            };
            value = (value << 4) | u32::from(digit);
            pos += 1;
        }
        if pos != src + size {
            return syntax(format!("expecting {size} hex chars"));
        }
        Ok((value, pos))
    }

    /// One code point of the grammar text, which the reference assumes is
    /// valid UTF-8: the first byte gives the length, a stray continuation
    /// byte counts as one character, and the text's end cuts a sequence
    /// short without complaint.
    fn utf8(&self, src: usize) -> (u32, usize) {
        const LENGTH: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
        let first = self.at(src);
        let len = LENGTH[usize::from(first >> 4)];
        let mask = ((1u32 << (8 - len)) - 1) as u8;
        let mut value = u32::from(first & mask);
        let mut pos = src + 1;
        while pos < src + len && self.at(pos) != 0 {
            value = (value << 6) + u32::from(self.at(pos) & 0x3f);
            pos += 1;
        }
        (value, pos)
    }

    /// `parse_char`: one character of a literal or a class, escapes
    /// resolved.
    fn char(&self, src: usize) -> Result<(u32, usize), GrammarError> {
        match self.at(src) {
            b'\\' => match self.at(src + 1) {
                b'x' => self.hex(src + 2, 2),
                b'u' => self.hex(src + 2, 4),
                b'U' => self.hex(src + 2, 8),
                b't' => Ok((u32::from(b'\t'), src + 2)),
                b'r' => Ok((u32::from(b'\r'), src + 2)),
                b'n' => Ok((u32::from(b'\n'), src + 2)),
                c @ (b'\\' | b'"' | b'[' | b']' | b'-') => Ok((u32::from(c), src + 2)),
                _ => syntax("unknown escape"),
            },
            0 => syntax("unexpected end of input"),
            _ => Ok(self.utf8(src)),
        }
    }

    fn alternates(
        &mut self,
        src: usize,
        rule_name: &str,
        rule_id: u32,
        nested: bool,
        depth: u32,
    ) -> Result<usize, GrammarError> {
        let mut rule = Vec::new();
        let mut pos = self.sequence(src, rule_name, &mut rule, nested, depth)?;
        while self.at(pos) == b'|' {
            rule.push(el(Kind::Alt, 0));
            pos = self.space(pos + 1, true);
            pos = self.sequence(pos, rule_name, &mut rule, nested, depth)?;
        }
        rule.push(el(Kind::End, 0));
        self.add_rule(rule_id, rule);
        Ok(pos)
    }

    /// Rewrites the item that starts at `last_sym_start` (a whole literal,
    /// a class, a reference or a group) as a repetition of itself:
    ///
    /// ```text
    /// S{m,n} --> S S S (m times) S'(n-m)
    ///            S'(x)   ::= S S'(x-1) |
    ///            (... n-m definitions of these S' rules ...)
    ///            S'(1)   ::= S |
    /// S{m,} -->  S S S (m times) S'
    ///            S'     ::= S S' |
    /// S*     --> S{0,}
    /// S+     --> S{1,}
    /// S?     --> S{0,1}
    /// ```
    ///
    /// `max` is `None` for no upper limit. `prev_rules` is the reference's
    /// guard against repetitions of repetitions blowing up.
    fn repeat(
        &mut self,
        rule: &mut Vec<Element>,
        last_sym_start: usize,
        prev_rules: &mut u64,
        rule_name: &str,
        min: u64,
        max: Option<u64>,
    ) -> Result<(), GrammarError> {
        if last_sym_start == rule.len() {
            return syntax("expecting preceding item to */+/?/{");
        }
        let previous: Vec<Element> = rule[last_sym_start..].to_vec();

        let total_rules = match max {
            Some(max) if max > 0 => max,
            _ if min > 0 => min,
            _ => 1,
        };
        if prev_rules.saturating_mul(total_rules) > MAX_REPETITION {
            return syntax(
                "number of rules that are going to be repeated multiplied by the new repetition \
                 exceeds sane defaults",
            );
        }

        if min == 0 {
            rule.truncate(last_sym_start);
        } else {
            for _ in 1..min {
                rule.extend_from_slice(&previous);
            }
        }

        let optional = match max {
            None => 1,
            Some(max) => max - min,
        };
        let mut last_id = 0;
        for i in 0..optional {
            let mut recursive = previous.clone();
            let id = self.generate_symbol_id(rule_name);
            if i > 0 || max.is_none() {
                let target = if max.is_none() { id } else { last_id };
                recursive.push(el(Kind::RuleRef, target));
            }
            recursive.push(el(Kind::Alt, 0));
            recursive.push(el(Kind::End, 0));
            self.add_rule(id, recursive);
            last_id = id;
        }
        if optional > 0 {
            rule.push(el(Kind::RuleRef, last_id));
        }
        *prev_rules = prev_rules.saturating_mul(total_rules);
        Ok(())
    }

    fn sequence(
        &mut self,
        src: usize,
        rule_name: &str,
        rule: &mut Vec<Element>,
        nested: bool,
        depth: u32,
    ) -> Result<usize, GrammarError> {
        let mut last_sym_start = rule.len();
        let mut pos = src;
        let mut prev_rules: u64 = 1;

        loop {
            match self.at(pos) {
                b'"' => {
                    pos += 1;
                    last_sym_start = rule.len();
                    prev_rules = 1;
                    while self.at(pos) != b'"' {
                        let (value, next) = self.char(pos)?;
                        pos = next;
                        rule.push(el(Kind::Char, value));
                    }
                    pos = self.space(pos + 1, nested);
                }
                b'[' => {
                    pos += 1;
                    let mut start = Kind::Char;
                    if self.at(pos) == b'^' {
                        pos += 1;
                        start = Kind::CharNot;
                    }
                    last_sym_start = rule.len();
                    prev_rules = 1;
                    while self.at(pos) != b']' {
                        let (value, next) = self.char(pos)?;
                        pos = next;
                        let kind = if last_sym_start < rule.len() {
                            Kind::CharAlt
                        } else {
                            start
                        };
                        rule.push(el(kind, value));
                        // A `-` right before the `]` is a member, not a range.
                        if self.at(pos) == b'-' && self.at(pos + 1) != b']' {
                            let (upper, next) = self.char(pos + 1)?;
                            pos = next;
                            rule.push(el(Kind::CharRngUpper, upper));
                        }
                    }
                    pos = self.space(pos + 1, nested);
                }
                b'<' | b'!' => return Err(GrammarError::Unsupported("a token terminal")),
                c if is_word(c) => {
                    let name_end = self.name(pos)?;
                    let name = String::from_utf8_lossy(&self.src[pos..name_end]).into_owned();
                    let id = self.symbol_id(&name);
                    pos = self.space(name_end, nested);
                    last_sym_start = rule.len();
                    prev_rules = 1;
                    rule.push(el(Kind::RuleRef, id));
                }
                b'(' => {
                    if depth >= RECURSIVE_LIMIT {
                        return syntax("grammar recursion depth limit exceeded");
                    }
                    pos = self.space(pos + 1, true);
                    let symbols_before = self.symbols.len();
                    let sub_rule = self.generate_symbol_id(rule_name);
                    pos = self.alternates(pos, rule_name, sub_rule, true, depth + 1)?;
                    prev_rules = (self.symbols.len().saturating_sub(symbols_before) as u64).max(1);
                    last_sym_start = rule.len();
                    rule.push(el(Kind::RuleRef, sub_rule));
                    if self.at(pos) != b')' {
                        return syntax("expecting ')'");
                    }
                    pos = self.space(pos + 1, nested);
                }
                b'.' => {
                    last_sym_start = rule.len();
                    prev_rules = 1;
                    rule.push(el(Kind::CharAny, 0));
                    pos = self.space(pos + 1, nested);
                }
                b'*' => {
                    pos = self.space(pos + 1, nested);
                    self.repeat(rule, last_sym_start, &mut prev_rules, rule_name, 0, None)?;
                }
                b'+' => {
                    pos = self.space(pos + 1, nested);
                    self.repeat(rule, last_sym_start, &mut prev_rules, rule_name, 1, None)?;
                }
                b'?' => {
                    pos = self.space(pos + 1, nested);
                    self.repeat(rule, last_sym_start, &mut prev_rules, rule_name, 0, Some(1))?;
                }
                b'{' => {
                    pos = self.space(pos + 1, nested);
                    if !is_digit(self.at(pos)) {
                        return syntax("expecting an int");
                    }
                    let (min, next) = self.int(pos)?;
                    pos = self.space(next, nested);

                    let mut max = None;
                    match self.at(pos) {
                        b'}' => {
                            max = Some(min);
                            pos = self.space(pos + 1, nested);
                        }
                        b',' => {
                            pos = self.space(pos + 1, nested);
                            if is_digit(self.at(pos)) {
                                let (value, next) = self.int(pos)?;
                                max = Some(value);
                                pos = self.space(next, nested);
                            }
                            if self.at(pos) != b'}' {
                                return syntax("expecting '}'");
                            }
                            pos = self.space(pos + 1, nested);
                        }
                        _ => return syntax("expecting ','"),
                    }
                    if min > MAX_REPETITION {
                        return syntax("number of repetitions exceeds sane defaults");
                    }
                    // An upper limit past the threshold is quietly taken as
                    // no limit, which is what the reference does.
                    if max.is_some_and(|max| max > MAX_REPETITION) {
                        max = None;
                    }
                    if max.is_some_and(|max| max < min) {
                        return syntax("incorrect number of repetitions");
                    }
                    self.repeat(rule, last_sym_start, &mut prev_rules, rule_name, min, max)?;
                }
                _ => break,
            }
        }
        Ok(pos)
    }

    fn rule(&mut self, src: usize) -> Result<usize, GrammarError> {
        let name_end = self.name(src)?;
        let mut pos = self.space(name_end, false);
        let name = String::from_utf8_lossy(&self.src[src..name_end]).into_owned();
        let id = self.symbol_id(&name);

        if !(self.at(pos) == b':' && self.at(pos + 1) == b':' && self.at(pos + 2) == b'=') {
            return syntax("expecting ::=");
        }
        pos = self.space(pos + 3, true);
        pos = self.alternates(pos, &name, id, false, 0)?;

        match self.at(pos) {
            b'\r' => pos += if self.at(pos + 1) == b'\n' { 2 } else { 1 },
            b'\n' => pos += 1,
            0 => {}
            _ => return syntax("expecting newline or end"),
        }
        Ok(self.space(pos, true))
    }

    fn parse(&mut self) -> Result<(), GrammarError> {
        let mut pos = self.space(0, true);
        while self.at(pos) != 0 {
            pos = self.rule(pos)?;
        }
        for rule in &self.rules {
            if rule.is_empty() {
                return syntax("Undefined rule");
            }
            for element in rule {
                if element.kind == Kind::RuleRef {
                    let target = element.value as usize;
                    if target >= self.rules.len() || self.rules[target].is_empty() {
                        let name = self
                            .symbols
                            .iter()
                            .find(|(_, id)| **id == element.value)
                            .map_or("?", |(name, _)| name.as_str());
                        return syntax(format!("Undefined rule identifier '{name}'"));
                    }
                }
            }
        }
        Ok(())
    }
}

/// `llama_grammar_detect_left_recursion`. A rule "may be empty" here only
/// when one of its alternates is written empty, not when it could derive
/// the empty string through other rules; that is the reference's test and
/// it decides which grammars are refused.
fn detect_left_recursion(
    rules: &[Vec<Element>],
    index: usize,
    visited: &mut [bool],
    in_progress: &mut [bool],
    may_be_empty: &mut [bool],
    depth: u32,
) -> Result<bool, GrammarError> {
    if in_progress[index] {
        return Ok(true);
    }
    if depth > RECURSIVE_LIMIT {
        return syntax("grammar rules are chained too deep");
    }
    in_progress[index] = true;
    let rule = &rules[index];

    let mut at_rule_start = true;
    for element in rule {
        if is_end_of_sequence(*element) {
            if at_rule_start {
                may_be_empty[index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    // Recurse into the leftmost reference of each alternate, and into the
    // next one for as long as the one before may be empty.
    let mut recurse = true;
    for element in rule {
        if element.kind == Kind::RuleRef && recurse {
            let target = element.value as usize;
            if detect_left_recursion(rules, target, visited, in_progress, may_be_empty, depth + 1)?
            {
                return Ok(true);
            }
            if !may_be_empty[target] {
                recurse = false;
            }
        } else {
            recurse = is_end_of_sequence(*element);
        }
    }

    in_progress[index] = false;
    visited[index] = true;
    Ok(false)
}

/// Left recursion that [`detect_left_recursion`] misses: a rule that
/// reaches itself in leftmost place, with something left to match after
/// it, through rules that can derive the empty string without having an
/// empty alternate of their own (`e ::= "q"?`). The reference does not refuse such a grammar; it builds stacks
/// without end and runs out of memory while initialising it. Here it is
/// refused instead, which is the one place this port knowingly differs.
fn detect_hidden_left_recursion(rules: &[Vec<Element>]) -> Option<usize> {
    let alternates = |rule: &[Element]| -> Vec<Vec<Element>> {
        rule.split(|element| is_end_of_sequence(*element))
            .map(<[Element]>::to_vec)
            .collect::<Vec<_>>()
    };
    let split: Vec<Vec<Vec<Element>>> = rules
        .iter()
        .map(|rule| {
            // `split` gives one run per `Alt` and a last, empty run after `End`.
            let mut runs = alternates(rule);
            runs.pop();
            runs
        })
        .collect();

    // Which rules derive the empty string, to a fixed point.
    let mut nullable = vec![false; rules.len()];
    loop {
        let mut changed = false;
        for (index, runs) in split.iter().enumerate() {
            if nullable[index] {
                continue;
            }
            let empty = runs.iter().any(|run| {
                run.iter()
                    .all(|e| e.kind == Kind::RuleRef && nullable[e.value as usize])
            });
            if empty {
                nullable[index] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // The rules each rule can start with: leftmost references, and the
    // ones after a nullable prefix. An edge "grows" when something follows
    // the reference in its alternate, so taking it leaves a place on the
    // stack.
    let leftmost: Vec<Vec<(usize, bool)>> = split
        .iter()
        .map(|runs| {
            let mut out = Vec::new();
            for run in runs {
                for (at, element) in run.iter().enumerate() {
                    if element.kind != Kind::RuleRef {
                        break;
                    }
                    out.push((element.value as usize, at + 1 < run.len()));
                    if !nullable[element.value as usize] {
                        break;
                    }
                }
            }
            out
        })
        .collect();

    // A cycle through tail references only is finite: the matcher's
    // stacks do not grow on it and it sees the same stack again. A cycle
    // through a growing edge `from -> to` is one where `from` can be
    // reached again from `to`.
    let reaches = |start: usize, goal: usize| {
        let mut seen = vec![false; rules.len()];
        let mut todo = vec![start];
        while let Some(node) = todo.pop() {
            if node == goal {
                return true;
            }
            if !std::mem::replace(&mut seen[node], true) {
                todo.extend(leftmost[node].iter().map(|&(target, _)| target));
            }
        }
        false
    };
    (0..rules.len()).find(|&from| {
        leftmost[from]
            .iter()
            .any(|&(to, grows)| grows && reaches(to, from))
    })
}

/// A place in a grammar: an index into [`Grammar::elements`].
pub type Position = u32;

/// The places a parse must return to, innermost last. Empty means the
/// grammar may end.
pub type Stack = Vec<Position>;

/// A parsed grammar. It does not change once built, so states share it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grammar {
    /// Every rule's elements, one rule after another. Each rule ends with
    /// `End`, so the element after any other element exists.
    elements: Vec<Element>,
    /// Where each rule starts in `elements`, by rule number.
    starts: Vec<Position>,
    /// The stacks a fresh state starts with.
    initial: Vec<Stack>,
}

impl Grammar {
    /// Parses `text` with the start symbol `root`, which is what the
    /// reference server uses for a request's grammar.
    pub fn parse(text: &str) -> Result<Grammar, GrammarError> {
        Grammar::parse_with_root(text.as_bytes(), "root")
    }

    /// Parses `text`, read as the reference reads it: as bytes, up to the
    /// first NUL if there is one.
    pub fn parse_with_root(text: &[u8], root: &str) -> Result<Grammar, GrammarError> {
        let mut parser = Parser::new(text);
        parser.parse()?;
        if parser.rules.is_empty() {
            return Err(GrammarError::Empty);
        }
        let root_rule = parser
            .lookup(root)
            .ok_or_else(|| GrammarError::NoRoot(root.to_string()))?
            as usize;
        // The start symbol can be a name that was only referenced, where a
        // repetition of zero took the reference out again (`a ::= root{0}`):
        // it has a number and no rule. The reference reads past its rules
        // there and crashes.
        if parser.rules.get(root_rule).is_none_or(Vec::is_empty) {
            return Err(GrammarError::NoRoot(root.to_string()));
        }
        let rules = parser.rules;

        let mut visited = vec![false; rules.len()];
        let mut in_progress = vec![false; rules.len()];
        let mut may_be_empty = vec![false; rules.len()];
        for rule in 0..rules.len() {
            if visited[rule] {
                continue;
            }
            if detect_left_recursion(
                &rules,
                rule,
                &mut visited,
                &mut in_progress,
                &mut may_be_empty,
                0,
            )? {
                return Err(GrammarError::LeftRecursion { rule });
            }
        }
        if let Some(rule) = detect_hidden_left_recursion(&rules) {
            return Err(GrammarError::LeftRecursion { rule });
        }

        let mut starts = Vec::with_capacity(rules.len());
        let mut elements = Vec::new();
        for rule in &rules {
            starts.push(elements.len() as Position);
            elements.extend_from_slice(rule);
        }
        let mut grammar = Grammar {
            elements,
            starts,
            initial: Vec::new(),
        };

        // One stack per alternate of the start rule, each advanced to its
        // terminals.
        let mut initial = Vec::new();
        let mut pos = grammar.starts[root_rule];
        loop {
            let mut stack = Stack::new();
            if !is_end_of_sequence(grammar.at(pos)) {
                stack.push(pos);
            }
            grammar.advance_stack(stack, &mut initial);
            while !is_end_of_sequence(grammar.at(pos)) {
                pos += 1;
            }
            if grammar.at(pos).kind == Kind::Alt {
                pos += 1;
            } else {
                break;
            }
        }
        grammar.initial = initial;
        Ok(grammar)
    }

    /// The elements of rule `rule`, `End` included. Rules are numbered in
    /// the order their names first appear; the rules a repetition or a
    /// group makes up are numbered as they are made.
    pub fn rule(&self, rule: usize) -> &[Element] {
        let start = self.starts[rule] as usize;
        let end = self
            .starts
            .get(rule + 1)
            .map_or(self.elements.len(), |next| *next as usize);
        &self.elements[start..end]
    }

    /// How many rules there are, made-up ones included.
    pub fn rules(&self) -> usize {
        self.starts.len()
    }

    fn at(&self, pos: Position) -> Element {
        self.elements[pos as usize]
    }

    /// `llama_grammar_match_char`: does `chr` satisfy the terminal at
    /// `pos`, and where is the element after that terminal.
    fn match_char(&self, mut pos: Position, chr: u32) -> (bool, Position) {
        let first = self.at(pos).kind;
        let positive = matches!(first, Kind::Char | Kind::CharAny);
        debug_assert!(positive || first == Kind::CharNot);
        let mut found = false;
        loop {
            let here = self.at(pos);
            let next = self.at(pos + 1);
            if next.kind == Kind::CharRngUpper {
                found = found || (here.value <= chr && chr <= next.value);
                pos += 2;
            } else if here.kind == Kind::CharAny {
                found = true;
                pos += 1;
            } else {
                found = found || here.value == chr;
                pos += 1;
            }
            if self.at(pos).kind != Kind::CharAlt {
                break;
            }
        }
        (found == positive, pos)
    }

    /// `llama_grammar_match_partial_char`: could some way of finishing the
    /// unfinished sequence satisfy the terminal at `pos`.
    fn match_partial_char(&self, mut pos: Position, partial: PartialUtf8) -> bool {
        let positive = matches!(self.at(pos).kind, Kind::Char | Kind::CharAny);
        let n_remain = partial.n_remain;

        // Invalid, or a 7-bit character spread over two bytes (overlong).
        if n_remain < 0 || (n_remain == 1 && partial.value < 2) {
            return false;
        }

        // The code points the sequence could still become.
        let shift = (n_remain * 6) as u32;
        let mut low = partial.value.wrapping_shl(shift);
        let high = low | (1u32.wrapping_shl(shift)).wrapping_sub(1);
        if low == 0 {
            if n_remain == 2 {
                low = 1 << 11;
            } else if n_remain == 3 {
                low = 1 << 16;
            }
        }

        loop {
            let here = self.at(pos);
            let next = self.at(pos + 1);
            if next.kind == Kind::CharRngUpper {
                if here.value <= high && low <= next.value {
                    return positive;
                }
                pos += 2;
            } else if here.kind == Kind::CharAny {
                return true;
            } else {
                if low <= here.value && here.value <= high {
                    return positive;
                }
                pos += 1;
            }
            if self.at(pos).kind != Kind::CharAlt {
                break;
            }
        }
        !positive
    }

    /// `llama_grammar_advance_stack`: turns one stack into every stack it
    /// can become by expanding rule references, each ending at a terminal
    /// or empty, and adds those to `out` unless they are there already.
    fn advance_stack(&self, stack: Stack, out: &mut Vec<Stack>) {
        let mut todo = vec![stack];
        let mut seen: HashSet<Stack> = HashSet::new();

        while let Some(current) = todo.pop() {
            if seen.contains(&current) {
                continue;
            }
            seen.insert(current.clone());

            let Some(&pos) = current.last() else {
                if !out.contains(&current) {
                    out.push(current);
                }
                continue;
            };

            match self.at(pos).kind {
                Kind::RuleRef => {
                    let mut sub = self.starts[self.at(pos).value as usize];
                    loop {
                        // The stack without the reference, then what follows
                        // the reference, then this alternate.
                        let mut next = current[..current.len() - 1].to_vec();
                        if !is_end_of_sequence(self.at(pos + 1)) {
                            next.push(pos + 1);
                        }
                        if !is_end_of_sequence(self.at(sub)) {
                            next.push(sub);
                        }
                        todo.push(next);
                        while !is_end_of_sequence(self.at(sub)) {
                            sub += 1;
                        }
                        if self.at(sub).kind == Kind::Alt {
                            sub += 1;
                        } else {
                            break;
                        }
                    }
                }
                Kind::Char | Kind::CharNot | Kind::CharAny => {
                    if !out.contains(&current) {
                        out.push(current);
                    }
                }
                // A stack is never left on the end of an alternate or in
                // the middle of a class.
                Kind::End | Kind::Alt | Kind::CharRngUpper | Kind::CharAlt => {
                    unreachable!("grammar stack left inside a rule")
                }
            }
        }
    }

    /// The stack after its top terminal has matched: the terminal is
    /// replaced by what follows it, if anything does.
    fn after_terminal(&self, stack: &[Position], after: Position) -> Stack {
        let mut next = stack[..stack.len() - 1].to_vec();
        if !is_end_of_sequence(self.at(after)) {
            next.push(after);
        }
        next
    }

    /// `llama_grammar_reject_step`: checks the code point at `depth` of
    /// each candidate in `cur` against one stack, adding to `rejects` the
    /// ones it rules out. For an empty stack that is all there is and the
    /// result is `None`. Otherwise the result is the candidates that
    /// matched, to be checked one code point further, and the stacks to
    /// check them against; a candidate in neither list ended here and is
    /// accepted.
    fn reject_step(
        &self,
        stack: &[Position],
        candidates: &Candidates<'_>,
        depth: usize,
        cur: &[u32],
        rejects: &mut Vec<u32>,
    ) -> Option<(Vec<u32>, Vec<Stack>)> {
        let Some(&top) = stack.last() else {
            for &i in cur {
                if candidates.code_point(i, depth) != 0 || candidates.partial(i).n_remain != 0 {
                    rejects.push(i);
                }
            }
            return None;
        };

        let mut next = Vec::new();
        for &i in cur {
            let chr = candidates.code_point(i, depth);
            if chr == 0 {
                // Out of whole code points: rejected only when it ends in
                // an unfinished sequence that cannot satisfy this terminal.
                let partial = candidates.partial(i);
                if partial.n_remain != 0 && !self.match_partial_char(top, partial) {
                    rejects.push(i);
                }
            } else if self.match_char(top, chr).0 {
                next.push(i);
            } else {
                rejects.push(i);
            }
        }

        let after = self.match_char(top, 0).1;
        let mut next_stacks = Vec::new();
        self.advance_stack(self.after_terminal(stack, after), &mut next_stacks);
        Some((next, next_stacks))
    }

    /// `llama_grammar_reject_candidates`: the candidates no stack accepts.
    /// Each stack is given only what the stacks before it rejected, and a
    /// level is one code point deeper into the candidates, kept on a list
    /// instead of the call stack because a piece can be long.
    fn reject_candidates(&self, stacks: &[Stack], candidates: &Candidates<'_>) -> Vec<u32> {
        struct Level {
            stacks: Vec<Stack>,
            /// The stack in progress.
            i: usize,
            /// The candidates rejected by `stacks[..i]`.
            cur: Vec<u32>,
            /// What `stacks[i]` rejected at this code point.
            rejects: Vec<u32>,
        }

        let all: Vec<u32> = (0..candidates.len() as u32).collect();
        if stacks.is_empty() {
            return all;
        }
        let mut levels = vec![Level {
            stacks: stacks.to_vec(),
            i: 0,
            cur: all,
            rejects: Vec::new(),
        }];

        loop {
            let depth = levels.len() - 1;
            let level = &mut levels[depth];

            if level.i == level.stacks.len() || level.cur.is_empty() {
                if depth == 0 {
                    break;
                }
                // What every stack one code point on rejected is rejected
                // by the parent's stack in progress.
                let done = levels.pop().expect("a level was just read");
                let parent = &mut levels[depth - 1];
                parent.rejects.extend_from_slice(&done.cur);
                parent.cur = std::mem::take(&mut parent.rejects);
                parent.i += 1;
                continue;
            }

            let mut rejects = Vec::new();
            let step = self.reject_step(
                &level.stacks[level.i],
                candidates,
                depth,
                &level.cur,
                &mut rejects,
            );
            let Some((next, next_stacks)) = step else {
                level.cur = rejects;
                level.i += 1;
                continue;
            };
            level.rejects = rejects;
            levels.push(Level {
                stacks: next_stacks,
                i: 0,
                cur: next,
                rejects: Vec::new(),
            });
        }

        levels.pop().map(|level| level.cur).unwrap_or_default()
    }
}

/// A UTF-8 sequence cut off by the end of a piece: the bits read so far
/// and how many bytes are still to come. `n_remain` is -1 once the bytes
/// were found not to be UTF-8.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PartialUtf8 {
    pub value: u32,
    pub n_remain: i32,
}

/// `llama_grammar_decode_utf8`: appends the code points of `piece` to
/// `out`, then a 0 to mark the end, and returns what is left unfinished.
/// `start` is what the piece before left unfinished.
///
/// The piece is read as a C string, so it ends at its first NUL. The
/// reference's decoder is lenient in ways that decide masks, and all of
/// them are kept:
///
/// - Continuation bytes are checked only while finishing `start`. Inside
///   the piece any byte is taken as a continuation.
/// - A lead byte `0xF8..=0xFF` counts as the start of four bytes.
/// - Overlong forms and surrogates are not noticed. An overlong NUL
///   decodes to the code point 0, which a reader of `out` then takes for
///   the end mark, exactly as the reference's matcher does.
/// - A stray continuation byte where a character should start makes the
///   whole piece invalid: `out` gets only the end mark.
pub fn decode_utf8(piece: &[u8], start: PartialUtf8, out: &mut Vec<u32>) -> PartialUtf8 {
    const LENGTH: [i32; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4];
    let at = |pos: usize| piece.get(pos).copied().unwrap_or(0);
    let first_out = out.len();
    let mut pos = 0;
    let mut value = start.value;
    let mut n_remain = start.n_remain;

    // Finish what the piece before started.
    while at(pos) != 0 && n_remain > 0 {
        let byte = at(pos);
        if byte >> 6 != 2 {
            out.push(0);
            return PartialUtf8 {
                value: 0,
                n_remain: -1,
            };
        }
        value = (value << 6).wrapping_add(u32::from(byte & 0x3f));
        pos += 1;
        n_remain -= 1;
    }
    if start.n_remain > 0 && n_remain == 0 {
        out.push(value);
    }

    // Then whole sequences, the last of which may be cut off.
    while at(pos) != 0 {
        let first = at(pos);
        n_remain = LENGTH[usize::from(first >> 4)] - 1;
        if n_remain < 0 {
            out.truncate(first_out);
            out.push(0);
            return PartialUtf8 { value: 0, n_remain };
        }
        let mask = ((1u32 << (7 - n_remain)) - 1) as u8;
        value = u32::from(first & mask);
        pos += 1;
        while at(pos) != 0 && n_remain > 0 {
            value = (value << 6).wrapping_add(u32::from(at(pos) & 0x3f));
            pos += 1;
            n_remain -= 1;
        }
        if n_remain == 0 {
            out.push(value);
        }
    }
    out.push(0);
    PartialUtf8 { value, n_remain }
}

/// Decoded pieces to test against a state: for each candidate its code
/// points, closed by a 0, and what it leaves unfinished.
pub struct Candidates<'a> {
    /// Every candidate's code points, one run after another.
    code_points: &'a [u32],
    /// Where each candidate's run starts in `code_points`.
    starts: &'a [u32],
    partials: &'a [PartialUtf8],
}

impl<'a> Candidates<'a> {
    /// `starts[i]` is where candidate `i`'s code points begin; each run
    /// must end with the 0 that [`decode_utf8`] writes.
    pub fn new(code_points: &'a [u32], starts: &'a [u32], partials: &'a [PartialUtf8]) -> Self {
        assert_eq!(starts.len(), partials.len());
        Candidates {
            code_points,
            starts,
            partials,
        }
    }

    pub fn len(&self) -> usize {
        self.starts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    fn code_point(&self, candidate: u32, depth: usize) -> u32 {
        self.code_points[self.starts[candidate as usize] as usize + depth]
    }

    fn partial(&self, candidate: u32) -> PartialUtf8 {
        self.partials[candidate as usize]
    }
}

/// Why a piece could not be accepted. The reference throws for both; a
/// token the mask allowed never gets here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceptError {
    /// The piece does not continue the unfinished character before it, or
    /// starts with a stray continuation byte.
    InvalidUtf8,
    /// No stack survives the piece's characters.
    NoMatch,
}

impl fmt::Display for AcceptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AcceptError::InvalidUtf8 => write!(f, "invalid UTF-8 continuation in piece"),
            AcceptError::NoMatch => write!(f, "the grammar does not allow this piece"),
        }
    }
}

impl std::error::Error for AcceptError {}

/// Where a grammar's parse stands: the live stacks and the unfinished
/// UTF-8 sequence, if the last piece ended inside a character. Cloning one
/// is how a caller keeps a point to come back to; it copies the stacks and
/// shares the grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarState {
    grammar: Arc<Grammar>,
    stacks: Vec<Stack>,
    partial: PartialUtf8,
}

impl GrammarState {
    /// The state before any piece.
    pub fn new(grammar: Arc<Grammar>) -> GrammarState {
        let stacks = grammar.initial.clone();
        GrammarState {
            grammar,
            stacks,
            partial: PartialUtf8::default(),
        }
    }

    /// Back to the state before any piece.
    pub fn reset(&mut self) {
        self.stacks.clone_from(&self.grammar.initial);
        self.partial = PartialUtf8::default();
    }

    pub fn grammar(&self) -> &Arc<Grammar> {
        &self.grammar
    }

    /// True when the text so far is a whole sentence of the grammar, which
    /// is when an end-of-generation token is allowed. An unfinished
    /// character does not count against it; the reference does not look.
    pub fn is_complete(&self) -> bool {
        self.stacks.iter().any(Vec::is_empty)
    }

    /// The unfinished character the next piece has to continue.
    pub fn partial(&self) -> PartialUtf8 {
        self.partial
    }

    /// What tells this state from every other state of the same grammar.
    /// Two states with equal keys allow the same pieces. The order the
    /// stacks were found in does not count, and neither do the bits of a
    /// character that was finished (the decoder leaves the last code
    /// point in `value` when nothing is pending).
    pub fn key(&self) -> (Vec<Stack>, PartialUtf8) {
        let mut stacks = self.stacks.clone();
        stacks.sort_unstable();
        let partial = if self.partial.n_remain == 0 {
            PartialUtf8::default()
        } else {
            self.partial
        };
        (stacks, partial)
    }

    /// How many stacks are alive.
    pub fn stacks(&self) -> usize {
        self.stacks.len()
    }

    /// The candidates this state does not allow, as indices into
    /// `candidates`, which must have been decoded from [`Self::partial`].
    pub fn reject(&self, candidates: &Candidates<'_>) -> Vec<u32> {
        self.grammar.reject_candidates(&self.stacks, candidates)
    }

    /// Whether `piece` may come next. An empty piece and one that starts
    /// with a NUL never may: the reference masks those before it looks at
    /// the grammar.
    pub fn allows(&self, piece: &[u8]) -> bool {
        if piece.first().is_none_or(|&b| b == 0) {
            return false;
        }
        let mut code_points = Vec::with_capacity(piece.len() + 1);
        let partial = decode_utf8(piece, self.partial, &mut code_points);
        let candidates = Candidates::new(&code_points, &[0], std::slice::from_ref(&partial));
        self.reject(&candidates).is_empty()
    }

    /// [`Self::allows`] again, written the obvious way: one piece, one
    /// stack at a time, recursing a code point at a time. The tests hold
    /// the batched search to it.
    #[cfg(test)]
    pub(crate) fn allows_slowly(&self, piece: &[u8]) -> bool {
        fn accepts(
            grammar: &Grammar,
            stack: &[Position],
            code_points: &[u32],
            partial: PartialUtf8,
        ) -> bool {
            let chr = code_points[0];
            let Some(&top) = stack.last() else {
                return chr == 0 && partial.n_remain == 0;
            };
            if chr == 0 {
                return partial.n_remain == 0 || grammar.match_partial_char(top, partial);
            }
            let (matched, after) = grammar.match_char(top, chr);
            if !matched {
                return false;
            }
            let mut next = Vec::new();
            grammar.advance_stack(grammar.after_terminal(stack, after), &mut next);
            next.iter()
                .any(|stack| accepts(grammar, stack, &code_points[1..], partial))
        }

        if piece.first().is_none_or(|&b| b == 0) {
            return false;
        }
        let mut code_points = Vec::new();
        let partial = decode_utf8(piece, self.partial, &mut code_points);
        self.stacks
            .iter()
            .any(|stack| accepts(&self.grammar, stack, &code_points, partial))
    }

    /// `llama_grammar_accept_token`: moves the state past `piece`. The
    /// piece's whole characters are matched; an unfinished one at its end
    /// is only carried, and it is the mask that checks it can still
    /// become something allowed. On an error the state is left as it was
    /// (the reference throws with the state already overwritten, which no
    /// caller can use).
    pub fn accept(&mut self, piece: &[u8]) -> Result<(), AcceptError> {
        let mut code_points = Vec::with_capacity(piece.len() + 1);
        let partial = decode_utf8(piece, self.partial, &mut code_points);
        if partial.n_remain < 0 {
            return Err(AcceptError::InvalidUtf8);
        }
        code_points.pop();

        let grammar = &self.grammar;
        let mut stacks_new: Vec<Stack> = Vec::with_capacity(self.stacks.len());
        for stack in &self.stacks {
            if stack.is_empty() {
                continue;
            }
            let mut current = vec![stack.clone()];
            for &chr in &code_points {
                let mut next = Vec::new();
                for stack in &current {
                    // `llama_grammar_accept_chr`
                    let Some(&top) = stack.last() else { continue };
                    let (matched, after) = grammar.match_char(top, chr);
                    if matched {
                        grammar.advance_stack(grammar.after_terminal(stack, after), &mut next);
                    }
                }
                current = next;
                if current.is_empty() {
                    break;
                }
            }
            for survivor in current {
                if !stacks_new.contains(&survivor) {
                    stacks_new.push(survivor);
                }
            }
        }

        if stacks_new.is_empty() {
            return Err(AcceptError::NoMatch);
        }
        self.stacks = stacks_new;
        self.partial = partial;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grammar(text: &str) -> Arc<Grammar> {
        Arc::new(Grammar::parse(text).unwrap_or_else(|error| panic!("{error}\n{text}")))
    }

    /// Feeds `text` a byte at a time, which also exercises the carry of
    /// unfinished characters. `None` when some byte is not allowed.
    fn feed(grammar: &Arc<Grammar>, text: &[u8]) -> Option<GrammarState> {
        let mut state = GrammarState::new(grammar.clone());
        for byte in text {
            let piece = std::slice::from_ref(byte);
            if !state.allows(piece) {
                return None;
            }
            state.accept(piece).unwrap();
        }
        Some(state)
    }

    fn sentence(grammar: &Arc<Grammar>, text: &str) -> bool {
        feed(grammar, text.as_bytes()).is_some_and(|state| state.is_complete())
    }

    fn prefix(grammar: &Arc<Grammar>, text: &str) -> bool {
        feed(grammar, text.as_bytes()).is_some()
    }

    const LLISP: &str = r#"root ::= call | answer
answer ::= [^{ \t\n\r\x00] [^\x00]*
name ::= "\"notes.append\"" | "\"camera.list\""
call ::= "{\"capability\":" name ",\"args\":" object "}"
object ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"
pair ::= string ws ":" ws value
value ::= string | number | "true" | "false" | "null" | object | array
array ::= "[" ws ( value ( ws "," ws value )* )? ws "]"
string ::= "\"" ( [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] )* "\""
number ::= "-"? [0-9]+ ( "." [0-9]+ )?
ws ::= [ \t\n]*
"#;

    #[test]
    fn classes_are_stored_as_the_reference_stores_them() {
        use Kind::*;
        let g = grammar(LLISP);
        // Rules are numbered as their names first appear: root, call,
        // answer, then answer's made-up star rule, then name.
        assert_eq!(
            g.rule(0),
            [el(RuleRef, 1), el(Alt, 0), el(RuleRef, 2), el(End, 0)]
        );
        assert_eq!(
            g.rule(2),
            [
                el(CharNot, '{' as u32),
                el(CharAlt, ' ' as u32),
                el(CharAlt, 9),
                el(CharAlt, 10),
                el(CharAlt, 13),
                el(CharAlt, 0),
                el(RuleRef, 3),
                el(End, 0),
            ]
        );
        // `[^\x00]*` became `answer_3 ::= [^\x00] answer_3 |`.
        assert_eq!(
            g.rule(3),
            [el(CharNot, 0), el(RuleRef, 3), el(Alt, 0), el(End, 0)]
        );

        let g = grammar(
            "root ::= [^\"\\\\\\x00-\\x1f] [\"\\\\/bfnrt] [0-9] [a-] \"\\u00e9\\U0001F600\" .\n",
        );
        assert_eq!(
            g.rule(0),
            [
                el(CharNot, '"' as u32),
                el(CharAlt, '\\' as u32),
                el(CharAlt, 0),
                el(CharRngUpper, 0x1f),
                el(Char, '"' as u32),
                el(CharAlt, '\\' as u32),
                el(CharAlt, '/' as u32),
                el(CharAlt, 'b' as u32),
                el(CharAlt, 'f' as u32),
                el(CharAlt, 'n' as u32),
                el(CharAlt, 'r' as u32),
                el(CharAlt, 't' as u32),
                el(Char, '0' as u32),
                el(CharRngUpper, '9' as u32),
                el(Char, 'a' as u32),
                el(CharAlt, '-' as u32),
                el(Char, 0xe9),
                el(Char, 0x1f600),
                el(CharAny, 0),
                el(End, 0),
            ]
        );
    }

    #[test]
    fn repetitions_are_rewritten_as_the_reference_rewrites_them() {
        use Kind::*;
        let a = el(Char, 'a' as u32);
        // S? --> S' ::= S |
        let g = grammar("root ::= \"a\"?");
        assert_eq!(g.rule(0), [el(RuleRef, 1), el(End, 0)]);
        assert_eq!(g.rule(1), [a, el(Alt, 0), el(End, 0)]);
        // S+ --> S S', S' ::= S S' |
        let g = grammar("root ::= \"a\"+");
        assert_eq!(g.rule(0), [a, el(RuleRef, 1), el(End, 0)]);
        assert_eq!(g.rule(1), [a, el(RuleRef, 1), el(Alt, 0), el(End, 0)]);
        // S{2,4} --> S S S'(2), S'(2) ::= S S'(1) |, S'(1) ::= S |
        let g = grammar("root ::= \"a\"{2,4}");
        assert_eq!(g.rule(0), [a, a, el(RuleRef, 2), el(End, 0)]);
        assert_eq!(g.rule(1), [a, el(Alt, 0), el(End, 0)]);
        assert_eq!(g.rule(2), [a, el(RuleRef, 1), el(Alt, 0), el(End, 0)]);
        // S{3} is three of them and no rule; S{0} is nothing at all.
        let g = grammar("root ::= \"a\"{3} \"b\"{0}");
        assert_eq!(g.rule(0), [a, a, a, el(End, 0)]);
        // A literal is repeated whole, and a group is one item.
        let g = grammar("root ::= \"ab\"* (\"c\" | \"d\")?");
        assert!(sentence(&g, "ababd"));
        assert!(sentence(&g, ""));
        assert!(!prefix(&g, "aa"));
        // An upper limit past 2000 is taken as none.
        let g = grammar("root ::= \"a\"{1,3000}");
        assert_eq!(g.rule(0), [a, el(RuleRef, 1), el(End, 0)]);
        assert_eq!(g.rule(1), [a, el(RuleRef, 1), el(Alt, 0), el(End, 0)]);
    }

    #[test]
    fn what_the_reference_refuses_is_refused() {
        let syntax_errors = [
            "root ::= \"a\" \"\\q\"",
            "root ::= \"abc",
            "root ::= [abc",
            "root ::= *",
            "root ::= \"a\"{2001}",
            "root ::= \"a\"{3,2}",
            "root ::= \"a\"{,2}",
            "root ::= \"a\"{2",
            "root ::= \"\\x4\"",
            "root ::= \"\\u00e\"",
            "root ::= other",
            "root = \"a\"",
            "root ::= \"a\" )",
            "root ::= (\"a\"",
            "::= \"a\"",
            "root ::= \"a\"{40}{40}{2}",
        ];
        for text in syntax_errors {
            assert!(
                matches!(Grammar::parse(text), Err(GrammarError::Syntax(_))),
                "{text}: {:?}",
                Grammar::parse(text)
            );
        }
        assert_eq!(Grammar::parse(""), Err(GrammarError::Empty));
        assert_eq!(Grammar::parse("  # nothing\n"), Err(GrammarError::Empty));
        assert_eq!(
            Grammar::parse("start ::= \"a\""),
            Err(GrammarError::NoRoot("root".to_string()))
        );
        // `root` is a name here but never a rule: `{0}` took it out.
        for text in ["a ::= root{0}\n", "a ::= \"x\" root{0,0}\n"] {
            assert_eq!(
                Grammar::parse(text),
                Err(GrammarError::NoRoot("root".to_string())),
                "{text}"
            );
        }
        for text in [
            "root ::= root \"a\" | \"b\"",
            "root ::= a\na ::= b \"x\"\nb ::= a | \"y\"",
            // Leftmost after a rule with an empty alternate.
            "root ::= e root \"x\" | \"y\"\ne ::= \"q\" |",
            // The reference misses this one (`e` has no empty alternate of
            // its own, only through `?`) and never finishes building it.
            "root ::= e root \"x\" | \"y\"\ne ::= \"q\"?",
            "root ::= e f root \"x\" | \"y\"\ne ::= g\ng ::= \"q\"*\nf ::= \"r\"?",
        ] {
            assert!(
                matches!(
                    Grammar::parse(text),
                    Err(GrammarError::LeftRecursion { .. })
                ),
                "{text}"
            );
        }
        // A cycle through tail references is finite, and the reference
        // takes it.
        let g = grammar("root ::= (\"a\"*)* \"b\"");
        assert!(sentence(&g, "aab"));
        assert!(matches!(
            Grammar::parse("root ::= <[5]>"),
            Err(GrammarError::Unsupported(_))
        ));
        let error = Grammar::parse("root ::= \"a").unwrap_err();
        assert!(error.to_string().contains("failed to parse grammar"));
    }

    #[test]
    fn layout_follows_the_reference() {
        // Comments, blank lines, CRLF, a group over several lines, a name
        // with a hyphen, and a rule defined twice: the later one wins.
        let g = grammar(
            "# heading\n\nroot ::= item-list # trailing\r\nitem-list ::= item (\n  \",\" item\n)*\n\
             item ::= \"x\"\nitem ::= [0-9]+\n",
        );
        assert!(sentence(&g, "1,22,333"));
        assert!(!prefix(&g, "x"));
        // A rule ends at the line end outside parentheses, so the next
        // line must be a rule.
        assert!(Grammar::parse("root ::= \"a\"\n  | \"b\"\n").is_err());
        assert!(Grammar::parse("root ::= \"a\" |\n \"b\"\n").is_ok());
        // The text is a C string to the reference: a NUL ends it.
        let g = Arc::new(Grammar::parse_with_root(b"root ::= \"a\"\0 garbage ((", "root").unwrap());
        assert!(sentence(&g, "a"));
    }

    #[test]
    fn utf8_is_decoded_with_the_reference_s_leniency() {
        let none = PartialUtf8::default();
        let decode = |piece: &[u8], start| {
            let mut out = Vec::new();
            let partial = decode_utf8(piece, start, &mut out);
            (out, partial)
        };
        let p = |value, n_remain| PartialUtf8 { value, n_remain };

        assert_eq!(
            decode(b"a\xc3\xa9", none),
            (vec![0x61, 0xe9, 0], p(0xe9, 0))
        );
        // Cut after the lead byte, and after two of three bytes.
        assert_eq!(decode(b"a\xc3", none), (vec![0x61, 0], p(3, 1)));
        assert_eq!(decode(b"\xe2\x98", none), (vec![0], p(0x98, 1)));
        // Carried over and finished, then more.
        assert_eq!(
            decode(b"\x83b", p(0x98, 1)),
            (vec![0x2603, 0x62, 0], p(0x62, 0))
        );
        // Still unfinished after the piece.
        assert_eq!(decode(b"\x9f", p(0, 3)), (vec![0], p(0x1f, 2)));
        // A carried sequence must be continued; anything else is invalid.
        assert_eq!(decode(b"b", p(0x98, 1)), (vec![0], p(0, -1)));
        // A stray continuation byte at a character's start: invalid, and
        // what was decoded before it is dropped.
        assert_eq!(decode(b"ab\x80", none), (vec![0], p(0, -1)));
        // Inside the piece continuation bytes are not checked.
        assert_eq!(
            decode(b"\xc3A", none),
            (vec![(3 << 6) + 1, 0], p((3 << 6) + 1, 0))
        );
        // 0xF8 and up start four bytes.
        assert_eq!(decode(b"\xff", none), (vec![0], p(0xf, 3)));
        // The piece is a C string.
        assert_eq!(decode(b"a\0b", none), (vec![0x61, 0], p(0x61, 0)));
        // An overlong NUL is the code point 0 in the middle of the list.
        assert_eq!(decode(b"\xc0\x80a", none), (vec![0, 0x61, 0], p(0x61, 0)));
    }

    #[test]
    fn an_unfinished_character_is_judged_by_what_it_can_become() {
        // U+2603 is E2 98 83. After E2 the range is U+2000..=U+2FFF.
        let g = grammar("root ::= [\\u2600-\\u26ff]+");
        let state = GrammarState::new(g.clone());
        assert!(state.allows(b"\xe2"));
        assert!(state.allows(b"\xe2\x98"));
        assert!(state.allows(b"\xe2\x98\x83"));
        // E2 80 can only become U+2000..=U+203F.
        assert!(!state.allows(b"\xe2\x80"));
        assert!(!state.allows(b"\xe3"));
        assert!(!state.allows(b"a"));

        // After the lead byte only a continuation byte may follow, and
        // the character it finishes is matched then.
        let mut state = GrammarState::new(g.clone());
        state.accept(b"\xe2").unwrap();
        assert!(!state.allows(b"a"));
        assert!(!state.allows(b"\xe2"));
        assert!(state.allows(b"\x98"));
        // Not U+2600..: E2 80 80 is U+2000. The mask sees it coming.
        assert!(!state.allows(b"\x80"));
        assert!(!state.allows(b"\x80\x80"));
        assert_eq!(state.accept(b"a"), Err(AcceptError::InvalidUtf8));
        state.accept(b"\x98").unwrap();
        state.accept(b"\x83").unwrap();
        assert!(state.is_complete());
        assert_eq!(state.partial().n_remain, 0);

        // A negated class takes any unfinished character that is valid.
        let g = grammar("root ::= [^\\x00]*");
        let state = GrammarState::new(g);
        assert!(state.allows(b"\xf0\x9f"));
        // C0 and C1 can only start overlong forms.
        assert!(!state.allows(b"\xc0"));
        assert!(!state.allows(b"\xc1"));
        assert!(state.allows(b"\xc2"));
        assert!(!state.allows(b"\x80"));
        assert!(!state.allows(b""));
        assert!(!state.allows(b"\0a"));
    }

    #[test]
    fn an_answer_or_a_call_and_nothing_else() {
        let g = grammar(LLISP);
        assert!(sentence(&g, "Hello {world}"));
        assert!(!prefix(&g, " Hello"));
        assert!(!prefix(&g, "\nHello"));
        assert!(sentence(
            &g,
            r#"{"capability":"camera.list","args":{ "a" : [1, -2.5, true, null, {"b":"c\n\"d\""}] }}"#
        ));
        assert!(prefix(
            &g,
            r#"{"capability":"notes.append","args":{"t":"a\"#
        ));
        assert!(!prefix(
            &g,
            r#"{"capability":"notes.append","args":{"t":"a\u"#
        ));
        assert!(!prefix(&g, r#"{"capability":"notes.delete"#));
        assert!(!prefix(&g, r#"{"capability": "#));
        assert!(!prefix(&g, r#"{"capability":"camera.list","args":{}} "#));
        // `[0-9]+` takes a leading zero: the argument rules are loose JSON.
        assert!(prefix(&g, r#"{"capability":"camera.list","args":{"n":01"#));
        // A call is complete only at its last brace, and an answer after
        // its first character.
        let open = feed(&g, br#"{"capability":"camera.list","args":{}"#).unwrap();
        assert!(!open.is_complete());
        assert!(feed(&g, b"x").unwrap().is_complete());
        assert!(!GrammarState::new(g).is_complete());
    }

    #[test]
    fn a_state_can_be_kept_and_gone_back_to() {
        let g = grammar("root ::= \"ab\" [c-e]+");
        let mut state = GrammarState::new(g.clone());
        let fresh = state.clone();
        state.accept(b"ab").unwrap();
        let kept = state.clone();
        state.accept(b"cd").unwrap();
        assert!(state.is_complete());
        assert_ne!(state, kept);
        // A piece the grammar refuses leaves the state alone.
        assert_eq!(state.accept(b"x"), Err(AcceptError::NoMatch));
        assert!(state.allows(b"e"));
        state.reset();
        assert_eq!(state, fresh);
        assert!(kept.allows(b"c") && !kept.allows(b"a"));
    }
}
