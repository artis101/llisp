//! Code points the way the reference sees them: its UTF-8 decoder, which is
//! more forgiving than a correct one, and the "collapse" that turns each
//! code point into one byte standing for its class, which is what the
//! pre-tokenizer's regular expression is run over.
//!
//! Ported from llama.cpp at commit
//! `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`, `src/unicode.cpp`:
//! `unicode_cpt_from_utf8`, `unicode_cpt_to_utf8`, `unicode_cpt_flags_from_cpt`
//! and the collapse loop in `unicode_regex_split`.

use super::unicode_flags::{RANGES, WHITESPACE};

/// What a byte that starts no acceptable sequence decodes to.
pub(crate) const REPLACEMENT: u32 = 0xFFFD;

/// The code points of `bytes`, as `unicode_cpts_from_utf8` gives them.
///
/// This is not a UTF-8 validator. A sequence is taken when its lead byte, its
/// length and its continuation bytes fit and the value is not below the
/// smallest one that length may encode, so an encoded surrogate
/// (`ED A0 80`) is accepted as code point 0xD800. Anything else yields
/// [`REPLACEMENT`] and moves on by one byte, so a sequence cut short gives
/// one replacement for each of its bytes.
pub(crate) fn decode(bytes: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(bytes.len());
    let continues = |at: usize| bytes.get(at).is_some_and(|byte| byte & 0xC0 == 0x80);
    let low = |at: usize| u32::from(bytes[at] & 0x3F);
    let mut at = 0;
    while at < bytes.len() {
        let lead = bytes[at];
        let (cp, len) = if lead & 0x80 == 0 {
            (u32::from(lead), 1)
        } else if lead & 0x40 == 0 {
            // A continuation byte with nothing to continue.
            (REPLACEMENT, 1)
        } else if lead & 0x20 == 0 {
            let cp = (u32::from(lead & 0x1F) << 6)
                | bytes.get(at + 1).map_or(0, |b| u32::from(b & 0x3F));
            if continues(at + 1) && cp >= 0x80 {
                (cp, 2)
            } else {
                (REPLACEMENT, 1)
            }
        } else if lead & 0x10 == 0 {
            if continues(at + 1) && continues(at + 2) {
                let cp = (u32::from(lead & 0x0F) << 12) | (low(at + 1) << 6) | low(at + 2);
                if cp >= 0x800 {
                    (cp, 3)
                } else {
                    (REPLACEMENT, 1)
                }
            } else {
                (REPLACEMENT, 1)
            }
        } else if lead & 0x08 == 0 {
            if continues(at + 1) && continues(at + 2) && continues(at + 3) {
                let cp = (u32::from(lead & 0x07) << 18)
                    | (low(at + 1) << 12)
                    | (low(at + 2) << 6)
                    | low(at + 3);
                if (0x1_0000..=0x10_FFFF).contains(&cp) {
                    (cp, 4)
                } else {
                    (REPLACEMENT, 1)
                }
            } else {
                (REPLACEMENT, 1)
            }
        } else {
            (REPLACEMENT, 1)
        };
        out.push(cp);
        at += len;
    }
    out
}

/// Append the UTF-8 form of `cp`, as `unicode_cpt_to_utf8` writes it: by
/// size alone, so a surrogate comes back as the three bytes it was read
/// from. `cp` is at most 0x10FFFF.
pub(crate) fn encode(cp: u32, out: &mut Vec<u8>) {
    // Each cast keeps the low byte of a value already cut to fit one.
    if cp <= 0x7F {
        out.push(cp as u8);
    } else if cp <= 0x7FF {
        out.push(0xC0 | (cp >> 6) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    } else if cp <= 0xFFFF {
        out.push(0xE0 | (cp >> 12) as u8);
        out.push(0x80 | ((cp >> 6) & 0x3F) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    } else {
        out.push(0xF0 | ((cp >> 18) & 0x07) as u8);
        out.push(0x80 | ((cp >> 12) & 0x3F) as u8);
        out.push(0x80 | ((cp >> 6) & 0x3F) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    }
}

/// The class bytes the reference substitutes for a code point above ASCII.
/// They are bytes no ASCII character has, picked by the reference; the
/// regular expression's `\p{N}`, `\p{L}` and `\p{M}` are rewritten to match
/// [`NUMBER`], [`LETTER`] and [`MARK`].
pub(crate) const OTHER: u8 = 0xD0;
pub(crate) const NUMBER: u8 = 0xD1;
pub(crate) const LETTER: u8 = 0xD2;
pub(crate) const PUNCTUATION: u8 = 0xD3;
pub(crate) const MARK: u8 = 0xD4;
pub(crate) const SYMBOL: u8 = 0xD5;
/// Whitespace above ASCII becomes a vertical tab: something `\s` matches
/// that is neither `\r` nor `\n`.
pub(crate) const SPACE: u8 = 0x0B;

/// The one byte a code point is collapsed to before the regular expression
/// runs: itself when ASCII, else the byte of its class.
///
/// This is why the reference knows upper from lower case for ASCII letters
/// only: every other letter is the same byte, [`LETTER`].
pub(crate) fn class(cp: u32) -> u8 {
    if cp < 128 {
        return cp as u8;
    }
    if WHITESPACE.binary_search(&cp).is_ok() {
        return SPACE;
    }
    // The flags of the last range starting at or before `cp`. The table
    // starts at 0, so there is one.
    let after = RANGES.partition_point(|&(start, _)| start <= cp);
    match RANGES[after - 1].1 {
        0x02 => NUMBER,
        0x04 => LETTER,
        0x20 => PUNCTUATION,
        0x10 => MARK,
        0x40 => SYMBOL,
        // Undefined, separator, control.
        _ => OTHER,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utf8(cps: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &cp in cps {
            encode(cp, &mut out);
        }
        out
    }

    #[test]
    fn valid_text_decodes_as_rust_decodes_it() {
        let text = "ok é 日本 👨\u{200d}👩 \u{10FFFF}\u{80}\u{7ff}\u{800}\u{ffff}\u{10000}";
        let expected: Vec<u32> = text.chars().map(u32::from).collect();
        assert_eq!(decode(text.as_bytes()), expected);
        assert_eq!(utf8(&expected), text.as_bytes());
    }

    #[test]
    fn each_bad_byte_is_one_replacement() {
        let r = REPLACEMENT;
        // A lone lead byte, a lone continuation, bytes no sequence starts with.
        assert_eq!(decode(&[0xC3]), [r]);
        assert_eq!(decode(&[0x80, 0xBF]), [r, r]);
        assert_eq!(decode(&[0xFF, 0xFE, 0xF8]), [r, r, r]);
        // A lead byte followed by something that does not continue it.
        assert_eq!(decode(&[0xC3, 0x28]), [r, 0x28]);
        // Cut short: one replacement per byte, not one for the sequence.
        assert_eq!(decode(&[0xE2, 0x82]), [r, r]);
        assert_eq!(decode(&[0xF0, 0x9F, 0x98]), [r, r, r]);
        assert_eq!(decode(&[0xE2, 0x82, 0x20]), [r, r, 0x20]);
    }

    #[test]
    fn overlong_and_too_large_are_refused_but_surrogates_are_not() {
        let r = REPLACEMENT;
        assert_eq!(decode(&[0xC0, 0xAF]), [r, r]);
        assert_eq!(decode(&[0xC1, 0xBF]), [r, r]);
        assert_eq!(decode(&[0xE0, 0x9F, 0x80]), [r, r, r]);
        assert_eq!(decode(&[0xF0, 0x8F, 0xBF, 0xBF]), [r, r, r, r]);
        assert_eq!(decode(&[0xF4, 0x90, 0x80, 0x80]), [r, r, r, r]);
        // The reference has no surrogate check, and writes them back as read.
        assert_eq!(decode(&[0xED, 0xA0, 0x80]), [0xD800]);
        assert_eq!(decode(&[0xED, 0xBF, 0xBF]), [0xDFFF]);
        assert_eq!(
            utf8(&[0xD800, 0xDFFF]),
            [0xED, 0xA0, 0x80, 0xED, 0xBF, 0xBF]
        );
    }

    #[test]
    fn classes() {
        for cp in 0..128u32 {
            assert_eq!(class(cp), cp as u8);
        }
        assert_eq!(class(u32::from('é')), LETTER);
        assert_eq!(class(u32::from('Ж')), LETTER);
        assert_eq!(class(u32::from('日')), LETTER);
        assert_eq!(class(u32::from('٣')), NUMBER);
        assert_eq!(class(u32::from('½')), NUMBER);
        assert_eq!(class(u32::from('Ⅷ')), NUMBER);
        assert_eq!(class(0x0301), MARK);
        assert_eq!(class(0xFE0F), MARK);
        assert_eq!(class(u32::from('«')), PUNCTUATION);
        assert_eq!(class(u32::from('。')), PUNCTUATION);
        assert_eq!(class(u32::from('€')), SYMBOL);
        assert_eq!(class(u32::from('😀')), SYMBOL);
        // Zero-width joiner and space are format controls, not whitespace.
        assert_eq!(class(0x200D), OTHER);
        assert_eq!(class(0x200B), OTHER);
        assert_eq!(class(0xE000), OTHER);
        assert_eq!(class(0x10FFFF), OTHER);
        for cp in [
            0x85, 0xA0, 0x1680, 0x2000, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
        ] {
            assert_eq!(class(cp), SPACE, "{cp:#x}");
        }
    }

    #[test]
    fn the_table_is_as_copied() {
        assert!(RANGES.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(WHITESPACE.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(RANGES[0], (0, 0x80));
        assert_eq!(RANGES[RANGES.len() - 1].0, 0x11_0000);
        // Every entry but the end marker has exactly one category.
        assert!(
            RANGES[..RANGES.len() - 1]
                .iter()
                .all(|&(_, flags)| flags.count_ones() == 1)
        );
    }
}
