//! The pre-tokenizer: where one run of text is cut into words before BPE.
//!
//! The reference (llama.cpp at commit
//! `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`) does this with one regular
//! expression, `LLAMA_VOCAB_PRE_TYPE_GPT4O` in `src/llama-vocab.cpp`:
//!
//! ```text
//! [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
//! |[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
//! |\p{N}{1,3}
//! | ?[^\s\p{L}\p{N}]+[\r\n/]*
//! |\s*[\r\n]+
//! |\s+(?!\S)
//! |\s+
//! ```
//!
//! It does not run that over the text. `unicode_regex_split` in
//! `src/unicode.cpp` first replaces every code point by one byte (see
//! [`super::unicode::class`]), rewrites `\p{L}` to `[\xD2A-Za-z]`, `\p{N}` to
//! `[\xD10-9]` and `\p{M}` to `[\xD4]`, and runs `std::regex` over the bytes.
//! So `[^a-z]` and `[^A-Z]`, which stand in for "not lowercase" and "not
//! uppercase", only know ASCII: every other letter and every mark is both.
//! `écoleÉCOLE` is cut as `écoleÉ`, `COLE`. That is not what the model's
//! original tokenizer would do, and it is what this file does, because the
//! reference is what the engine is checked against.
//!
//! There is no regular expression engine here. The expression is small
//! enough to work out by hand what a backtracking matcher returns at each
//! position (leftmost match, alternatives in order, greedy), and [`word_end`]
//! is that, written as a scan. It was checked against the reference's own
//! `unicode_regex_split` on a corpus of texts; see the tests.

use super::unicode::{self, LETTER, MARK, NUMBER};

/// `\p{L}` after the rewrite.
fn letter(c: u8) -> bool {
    c == LETTER || c.is_ascii_alphabetic()
}

/// `\p{N}` after the rewrite.
fn number(c: u8) -> bool {
    c == NUMBER || c.is_ascii_digit()
}

/// What the lookahead `(?=[\p{L}\p{M}])` lets through: a letter or a mark.
fn wordy(c: u8) -> bool {
    letter(c) || c == MARK
}

/// `\s` in the C locale. Whitespace above ASCII was collapsed to 0x0B.
fn space(c: u8) -> bool {
    c == b' ' || (0x09..=0x0D).contains(&c)
}

fn newline(c: u8) -> bool {
    c == b'\n' || c == b'\r'
}

/// `[^\s\p{L}\p{N}]`: punctuation, symbols, marks, controls and the rest.
fn other(c: u8) -> bool {
    !space(c) && !letter(c) && !number(c)
}

/// Neither `[a-z]` nor `[A-Z]`, yet a letter or a mark: it can sit on
/// either side of the upper-to-lower boundary.
fn caseless(c: u8) -> bool {
    c == LETTER || c == MARK
}

/// `((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+` starting at
/// `from`: where it ends, or `None` when it does not match there.
///
/// The first group takes everything up to the first ASCII lowercase letter.
/// If there is one, the second group runs from it to the next ASCII
/// uppercase letter or the end of the run. If there is none, the first
/// group has taken the whole run and must give characters back until the
/// second group has one it accepts, which is the last caseless character:
/// the match ends just after it.
fn lower_word(t: &[u8], from: usize) -> Option<usize> {
    let mut last_caseless = None;
    let mut at = from;
    while at < t.len() && wordy(t[at]) {
        if t[at].is_ascii_lowercase() {
            let mut end = at + 1;
            while end < t.len() && wordy(t[end]) && !t[end].is_ascii_uppercase() {
                end += 1;
            }
            return Some(end);
        }
        if caseless(t[at]) {
            last_caseless = Some(at);
        }
        at += 1;
    }
    last_caseless.map(|at| at + 1)
}

/// `((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*` starting at
/// `from`, for the texts [`lower_word`] refused: those are the runs with no
/// ASCII lowercase letter and no caseless character, which leaves a run of
/// ASCII uppercase letters, taken whole by the first group.
fn upper_word(t: &[u8], from: usize) -> Option<usize> {
    let mut at = from;
    while at < t.len() && wordy(t[at]) {
        if !t[at].is_ascii_uppercase() {
            return None;
        }
        at += 1;
    }
    (at > from).then_some(at)
}

/// The optional `'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d` after a word, in
/// either case letter by letter: where the word ends with it included.
fn contraction(t: &[u8], end: usize) -> usize {
    const SUFFIXES: [&[u8]; 7] = [b"'s", b"'t", b"'re", b"'ve", b"'m", b"'ll", b"'d"];
    let rest = &t[end..];
    for suffix in SUFFIXES {
        if rest.len() >= suffix.len() && rest[..suffix.len()].eq_ignore_ascii_case(suffix) {
            return end + suffix.len();
        }
    }
    end
}

/// Where the word that starts at `at` ends. Always past `at`: every byte
/// starts some alternative.
fn word_end(t: &[u8], at: usize) -> usize {
    let c = t[at];

    // The two word alternatives, each with its optional one-character
    // prefix `[^\r\n\p{L}\p{N}]?` tried before going without.
    let prefix = !newline(c) && !letter(c) && !number(c);
    for word in [lower_word, upper_word] {
        if prefix
            && at + 1 < t.len()
            && let Some(end) = word(t, at + 1)
        {
            return contraction(t, end);
        }
        if let Some(end) = word(t, at) {
            return contraction(t, end);
        }
    }

    // `\p{N}{1,3}`
    if number(c) {
        let mut end = at + 1;
        while end < t.len() && end - at < 3 && number(t[end]) {
            end += 1;
        }
        return end;
    }

    // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let start = if c == b' ' && at + 1 < t.len() && other(t[at + 1]) {
        at + 1
    } else {
        at
    };
    if other(t[start]) {
        let mut end = start;
        while end < t.len() && other(t[end]) {
            end += 1;
        }
        while end < t.len() && (newline(t[end]) || t[end] == b'/') {
            end += 1;
        }
        return end;
    }

    // What is left is whitespace.
    let mut run = at;
    while run < t.len() && space(t[run]) {
        run += 1;
    }
    // `\s*[\r\n]+`: up to and including the last newline of the run.
    if let Some(last) = t[at..run].iter().rposition(|&c| newline(c)) {
        return at + last + 1;
    }
    // `\s+(?!\S)`: the whole run at the end of the text, else all of it but
    // the last character, which is left to prefix the next word.
    if run == t.len() {
        return run;
    }
    if run - at >= 2 {
        return run - 1;
    }
    // `\s+`
    run
}

/// The length of each word, in order, for a text given as its collapsed
/// class bytes (one per code point). The lengths add up to `classes.len()`.
pub(crate) fn split(classes: &[u8]) -> Vec<usize> {
    let mut lengths = Vec::new();
    let mut at = 0;
    while at < classes.len() {
        let end = word_end(classes, at);
        debug_assert!(end > at);
        lengths.push(end - at);
        at = end;
    }
    lengths
}

/// The words of one run of text, as bytes. The text is decoded the
/// reference's way, so a word holds `EF BF BD` wherever the text had a byte
/// that is not UTF-8: the words do not always add up to the text.
pub(crate) fn words(text: &[u8]) -> Vec<Vec<u8>> {
    let cps = unicode::decode(text);
    let classes: Vec<u8> = cps.iter().map(|&cp| unicode::class(cp)).collect();
    let mut at = 0;
    let mut words = Vec::new();
    for len in split(&classes) {
        let mut word = Vec::new();
        for &cp in &cps[at..at + len] {
            unicode::encode(cp, &mut word);
        }
        words.push(word);
        at += len;
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::tests::{field, hex, strings};

    fn shown(text: &str) -> Vec<String> {
        words(text.as_bytes())
            .into_iter()
            .map(|word| String::from_utf8(word).unwrap())
            .collect()
    }

    #[test]
    fn words_numbers_and_contractions() {
        assert_eq!(
            shown("Hello, world! It's 2024-12345 and 3.14159; I'LL don'T we've"),
            [
                "Hello", ",", " world", "!", " It's", " ", "202", "4", "-", "123", "45", " and",
                " ", "3", ".", "141", "59", ";", " I'LL", " don'T", " we've"
            ]
        );
    }

    #[test]
    fn case_is_only_known_for_ascii() {
        assert_eq!(
            shown("écoleÉCOLE ÀB HTTPServer camelCaseXMLParser"),
            [
                "écoleÉ",
                "COLE",
                " À",
                "B",
                " HTTPServer",
                " camel",
                "Case",
                "XMLParser"
            ]
        );
    }

    #[test]
    fn whitespace_runs() {
        assert_eq!(shown("  a   b  "), [" ", " a", "  ", " b", "  "]);
        assert_eq!(shown("a\n\n  b"), ["a", "\n\n", " ", " b"]);
        assert_eq!(shown("a \n \nb.\n"), ["a", " \n \n", "b", ".\n"]);
        assert_eq!(shown("x\r\ny"), ["x", "\r\n", "y"]);
        assert_eq!(shown("a\t\tb"), ["a", "\t", "\tb"]);
        // A no-break space is whitespace but U+200B is not.
        assert_eq!(
            shown("a\u{a0}\u{a0}b\u{200b}c"),
            ["a", "\u{a0}", "\u{a0}b", "\u{200b}c"]
        );
    }

    #[test]
    fn punctuation_takes_a_space_before_and_newlines_and_slashes_after() {
        assert_eq!(shown("x !!!\n/\n.y"), ["x", " !!!\n/\n", ".y"]);
        assert_eq!(shown("a//b"), ["a", "//", "b"]);
    }

    #[test]
    fn a_mark_can_prefix_join_or_stand_alone() {
        assert_eq!(
            shown("e\u{301} \u{301}X \u{301}"),
            ["e\u{301}", " \u{301}", "X", " \u{301}"]
        );
    }

    /// The reference's own splits, written by a tool that calls
    /// `unicode_regex_split` in the reference's library with the expression
    /// above. Needs no model.
    #[test]
    fn splits_match_the_reference() {
        let fixture = include_str!("../../tests/fixtures/tokenizer/splits.jsonl");
        let mut checked = 0;
        for line in fixture.lines().filter(|line| !line.is_empty()) {
            let text = hex(field(line, "hex"));
            let expected = strings(line, "words");
            assert_eq!(
                words(&text),
                expected,
                "text {:?}",
                String::from_utf8_lossy(&text)
            );
            checked += 1;
        }
        assert!(checked >= 100, "only {checked} cases in the fixture");
    }
}
