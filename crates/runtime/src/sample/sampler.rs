//! Picking a token from the logits.
//!
//! For the requests llisp sends, the reference server's sampler chain
//! (llama.cpp `common/sampling.cpp`, `src/llama-sampler.cpp`) comes down to
//! very little, because the model file sets `top_k = 0`, `top_p = 1` and
//! `min_p = 0` and every other stage is off by default:
//!
//! - Temperature 0: the highest logit among the tokens the grammar allows,
//!   the lowest id winning a tie. The reference gets there in two steps
//!   (take the best token, and only if the grammar refuses it mask
//!   everything and take the best again), and so does this, since matching
//!   one token is much cheaper than masking a vocabulary. The result is
//!   the same as masking first.
//! - Temperature above 0: a draw from `softmax(logits / T)` over the
//!   allowed tokens.
//!
//! What is not the reference's:
//!
//! - The random numbers. The reference draws from `std::mt19937` through
//!   `std::uniform_real_distribution`, and draws once more whenever the
//!   grammar refuses its first pick. Here the generator is SplitMix64 and
//!   the mask comes first, so a seed gives a repeatable sequence, with the
//!   reference's distribution, but not the reference's tokens.
//! - `top_k`, `top_p` and `min_p` exist for a caller that wants them, in
//!   the reference's order and with its formulas, and are off by default.
//!   With one of them on, the reference truncates before it consults the
//!   grammar and this truncates after; the two can differ.

use super::Constraint;

/// The knobs. The defaults are what a llisp request amounts to on the
/// reference server: greedy, nothing truncated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerParams {
    /// 0 (or less) is greedy.
    pub temperature: f32,
    /// Unused at temperature 0.
    pub seed: u64,
    /// Keep only the `top_k` highest logits. 0 keeps all.
    pub top_k: usize,
    /// Keep the most likely tokens whose probabilities reach `top_p`
    /// together. 1 keeps all.
    pub top_p: f32,
    /// Drop tokens less likely than `min_p` times the most likely one.
    /// 0 drops none.
    pub min_p: f32,
}

impl Default for SamplerParams {
    fn default() -> Self {
        SamplerParams {
            temperature: 0.0,
            seed: 0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }
}

/// A sampler for one generation. It holds the random stream, so make one
/// per request.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplerParams,
    rng: SplitMix64,
}

/// SplitMix64 (Steele, Lea and Flood): one addition and a mix per number.
/// Small, and good enough to pick a token.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`, from the top 53 bits.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Sampler {
    pub fn new(params: SamplerParams) -> Sampler {
        Sampler {
            params,
            rng: SplitMix64(params.seed),
        }
    }

    pub fn params(&self) -> &SamplerParams {
        &self.params
    }

    /// Picks the next token, or `None` when no token is allowed (or there
    /// are no logits). With a constraint only the vocabulary's tokens are
    /// considered, however wide `logits` is. The pick is not accepted
    /// here: the caller hands it to [`Constraint::accept`], so that it can
    /// also choose not to.
    pub fn sample(&mut self, logits: &[f32], constraint: Option<&Constraint>) -> Option<u32> {
        let n = match constraint {
            Some(constraint) => logits.len().min(constraint.table().n_tokens()),
            None => logits.len(),
        };
        let logits = &logits[..n];
        if self.params.temperature <= 0.0 {
            return greedy(logits, constraint);
        }

        let mut candidates: Vec<(u32, f32)> = match constraint {
            Some(constraint) => constraint
                .allowed()
                .iter()
                .take_while(|&id| (id as usize) < n)
                .map(|id| (id, logits[id as usize]))
                .collect(),
            None => (0..n as u32).zip(logits.iter().copied()).collect(),
        };
        top_k(&mut candidates, self.params.top_k);
        top_p(&mut candidates, self.params.top_p);
        min_p(&mut candidates, self.params.min_p);
        for (_, logit) in &mut candidates {
            *logit /= self.params.temperature;
        }
        draw(&candidates, self.rng.unit())
    }

    /// Steps past a position where the constraint allows exactly one
    /// token, without the logits: [`Self::sample`] would pick that token
    /// whatever they are, and above temperature 0 it draws one number to
    /// do it, which this draws too, so the stream stays where `sample`
    /// would leave it.
    pub fn forced(&mut self) {
        if self.params.temperature > 0.0 {
            self.rng.unit();
        }
    }
}

/// The reference's greedy pick over `ids`: the first is the favourite and
/// a later one replaces it only with a strictly higher logit, so ties and
/// NaNs leave the earlier id.
fn best(logits: &[f32], ids: impl Iterator<Item = u32>) -> Option<u32> {
    let mut selected: Option<u32> = None;
    for id in ids {
        match selected {
            Some(held) if logits[id as usize] > logits[held as usize] => selected = Some(id),
            None => selected = Some(id),
            _ => {}
        }
    }
    selected
}

fn greedy(logits: &[f32], constraint: Option<&Constraint>) -> Option<u32> {
    let first = best(logits, 0..logits.len() as u32)?;
    let Some(constraint) = constraint else {
        return Some(first);
    };
    if constraint.allows(first) {
        return Some(first);
    }
    // The reference now masks the refused tokens to negative infinity and
    // runs the same loop again from token 0. A refused token 0 is held at
    // negative infinity, so only a logit above that takes over: a NaN is
    // passed over unless it belongs to an allowed token 0. Where nothing
    // allowed beats negative infinity the reference keeps the refused
    // token 0; here the first allowed token is taken instead.
    let allowed = constraint.allowed();
    let mut ids = allowed
        .iter()
        .take_while(|&id| (id as usize) < logits.len())
        .peekable();
    let first_allowed = *ids.peek()?;
    let (mut held, mut top) = (None, f32::NEG_INFINITY);
    for id in ids {
        let logit = logits[id as usize];
        if id == 0 {
            (held, top) = (Some(0), logit);
        } else if logit > top {
            (held, top) = (Some(id), logit);
        }
    }
    Some(held.unwrap_or(first_allowed))
}

/// `llama_sampler_top_k_impl`: the `k` highest logits, highest first.
/// Equal logits keep id order here; the reference's partial sort leaves
/// their order unspecified.
fn top_k(candidates: &mut Vec<(u32, f32)>, k: usize) {
    if k == 0 || k >= candidates.len() {
        return;
    }
    sort_descending(candidates);
    candidates.truncate(k);
}

fn sort_descending(candidates: &mut [(u32, f32)]) {
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
}

/// `p_i = exp(l_i - max) / sum`, in the order given.
fn softmax(candidates: &[(u32, f32)]) -> Vec<f32> {
    let max = candidates
        .iter()
        .fold(f32::NEG_INFINITY, |max, &(_, logit)| max.max(logit));
    let weights: Vec<f32> = candidates
        .iter()
        .map(|&(_, logit)| (logit - max).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    weights.iter().map(|weight| weight / sum).collect()
}

/// Nucleus sampling as the reference does it: sort by probability and keep
/// the shortest run from the top whose probabilities add up to `p`.
fn top_p(candidates: &mut Vec<(u32, f32)>, p: f32) {
    if p >= 1.0 || candidates.is_empty() {
        return;
    }
    sort_descending(candidates);
    let probabilities = softmax(candidates);
    let mut cumulative = 0.0;
    let mut keep = candidates.len();
    for (i, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if cumulative >= p {
            keep = i + 1;
            break;
        }
    }
    candidates.truncate(keep);
}

/// Keeps tokens with `logit >= max + ln(min_p)`. The most likely token
/// always stays.
fn min_p(candidates: &mut Vec<(u32, f32)>, p: f32) {
    if p <= 0.0 || candidates.is_empty() {
        return;
    }
    let max = candidates
        .iter()
        .fold(f32::NEG_INFINITY, |max, &(_, logit)| max.max(logit));
    let least = max + p.ln();
    candidates.retain(|&(_, logit)| logit >= least);
}

/// `llama_sampler_dist_apply`: walks the candidates in order, adding up
/// `exp(logit - max)`, and stops at the first one that brings the sum to
/// `unit` times the total. `unit` is in `[0, 1)`.
fn draw(candidates: &[(u32, f32)], unit: f64) -> Option<u32> {
    let (first, _) = candidates.first()?;
    let max = candidates
        .iter()
        .fold(f32::NEG_INFINITY, |max, &(_, logit)| max.max(logit));
    let weights: Vec<f32> = candidates
        .iter()
        .map(|&(_, logit)| (logit - max).exp())
        .collect();
    let total: f64 = weights.iter().map(|&weight| f64::from(weight)).sum();
    let target = total * unit;
    let mut running = 0.0;
    for (&(id, _), &weight) in candidates.iter().zip(&weights) {
        running += f64::from(weight);
        // A weight of zero (a logit of negative infinity) is never the
        // one that reaches the target, except when everything is zero.
        if running >= target && weight > 0.0 {
            return Some(id);
        }
    }
    Some(*first)
}

#[cfg(test)]
mod tests {
    use super::super::testing::ListVocabulary;
    use super::super::{Grammar, TokenTable};
    use super::*;
    use std::sync::Arc;

    fn params(temperature: f32, seed: u64) -> SamplerParams {
        SamplerParams {
            temperature,
            seed,
            ..SamplerParams::default()
        }
    }

    /// Tokens `a b c d ab`, then end of generation as token 5.
    fn constraint(gbnf: &str) -> Constraint {
        let vocabulary = ListVocabulary::of(&[b"a", b"b", b"c", b"d", b"ab"]);
        Constraint::new(
            Arc::new(Grammar::parse(gbnf).unwrap()),
            Arc::new(TokenTable::new(&vocabulary)),
        )
    }

    #[test]
    fn greedy_takes_the_highest_logit_and_the_lowest_id_on_a_tie() {
        let mut sampler = Sampler::new(SamplerParams::default());
        assert_eq!(sampler.sample(&[0.0, 2.0, 2.0, 1.0], None), Some(1));
        assert_eq!(sampler.sample(&[3.0, 2.0, 3.0], None), Some(0));
        assert_eq!(sampler.sample(&[f32::NEG_INFINITY; 3], None), Some(0));
        assert_eq!(sampler.sample(&[], None), None);
        // A NaN never wins and never blocks, except in the first place,
        // where the reference's loop keeps it too.
        assert_eq!(sampler.sample(&[0.0, f32::NAN, 1.0], None), Some(2));
        assert_eq!(sampler.sample(&[f32::NAN, 5.0], None), Some(0));
        // A negative temperature is greedy as well.
        let mut sampler = Sampler::new(params(-1.0, 7));
        assert_eq!(sampler.sample(&[0.0, 1.0], None), Some(1));
    }

    #[test]
    fn greedy_under_a_grammar_is_the_best_allowed_token() {
        let mut constraint = constraint("root ::= \"a\" [bc]+");
        let mut sampler = Sampler::new(SamplerParams::default());
        //            a    b    c    d    ab   eog  (and a wider head)
        let logits = [1.0, 9.0, 9.0, 9.5, 1.0, 8.0, 99.0, 99.0];
        // Only `a` and `ab` may start; they tie, and the lower id wins.
        assert_eq!(sampler.sample(&logits, Some(&constraint)), Some(0));
        constraint.accept(0).unwrap();
        // `d` is the favourite and is refused; `b` and `c` tie.
        assert_eq!(sampler.sample(&logits, Some(&constraint)), Some(1));
        constraint.accept(1).unwrap();
        // Now the grammar could end, but `b` still has the higher logit.
        assert_eq!(sampler.sample(&logits, Some(&constraint)), Some(1));
        let mut ending = logits;
        ending[5] = 9.25;
        assert_eq!(sampler.sample(&ending, Some(&constraint)), Some(5));

        // Masking first gives the same picks.
        let mut masked = logits;
        constraint.apply(&mut masked[..]);
        assert_eq!(masked[6], 99.0);
        assert_eq!(sampler.sample(&masked[..6], None), Some(1));

        // Nothing allowed is `None`, not token 0.
        let done = {
            let mut done = self::constraint("root ::= \"a\"");
            done.accept(0).unwrap();
            done
        };
        assert_eq!(sampler.sample(&logits[..5], Some(&done)), None);
        assert_eq!(sampler.sample(&logits, Some(&done)), Some(5));

        // A NaN on an allowed token does not win the masked pick: the
        // reference holds the refused token 0 at negative infinity and only
        // a greater logit moves it.
        let either = self::constraint("root ::= [bc]");
        let nan = [9.0, f32::NAN, 5.0, 0.0, 0.0, 0.0];
        assert_eq!(sampler.sample(&nan, Some(&either)), Some(2));
        // Nothing allowed above negative infinity: the first allowed token,
        // where the reference would keep the refused token 0.
        let none = [9.0, f32::NAN, f32::NEG_INFINITY, 0.0, 0.0, 0.0];
        assert_eq!(sampler.sample(&none, Some(&either)), Some(1));
        // An allowed token 0 is held at its own logit and wins a tie.
        let first = self::constraint("root ::= [ab]");
        let tie = [1.0, 1.0, 0.0, 9.0, 0.0, 0.0];
        assert_eq!(sampler.sample(&tie, Some(&first)), Some(0));
    }

    #[test]
    fn a_seed_repeats_and_the_draws_follow_the_distribution() {
        let logits = [0.0f32, (2.0f32).ln(), (5.0f32).ln(), f32::NEG_INFINITY];
        let run = |seed| {
            let mut sampler = Sampler::new(params(1.0, seed));
            (0..4000)
                .map(|_| sampler.sample(&logits, None).unwrap())
                .collect::<Vec<u32>>()
        };
        let one = run(11);
        assert_eq!(one, run(11));
        assert_ne!(one, run(12));
        let share = |id| one.iter().filter(|&&t| t == id).count() as f64 / one.len() as f64;
        assert!((share(0) - 1.0 / 8.0).abs() < 0.02, "{}", share(0));
        assert!((share(1) - 2.0 / 8.0).abs() < 0.02, "{}", share(1));
        assert!((share(2) - 5.0 / 8.0).abs() < 0.02, "{}", share(2));
        assert_eq!(share(3), 0.0);

        // Temperature divides the logits: at 0.5 the odds are squared.
        let mut sampler = Sampler::new(params(0.5, 3));
        let picks: Vec<u32> = (0..4000)
            .map(|_| sampler.sample(&logits, None).unwrap())
            .collect();
        let share = |id| picks.iter().filter(|&&t| t == id).count() as f64 / picks.len() as f64;
        assert!((share(2) - 25.0 / 30.0).abs() < 0.02, "{}", share(2));
    }

    #[test]
    fn a_forced_token_leaves_the_stream_where_sampling_it_would() {
        let mut constraint = constraint("root ::= \"a\" \"b\" [cd]");
        constraint.accept(0).unwrap();
        assert_eq!(constraint.allowed().iter().collect::<Vec<_>>(), [1]);
        let logits = [0.0, -3.0, 9.0, 1.0, 2.0, 4.0];
        let free = [0.5, 1.0, 1.5, 0.2, 0.3, 0.1];
        for temperature in [0.0, 0.7] {
            let mut sampled = Sampler::new(params(temperature, 5));
            let mut skipped = sampled.clone();
            assert_eq!(sampled.sample(&logits, Some(&constraint)), Some(1));
            skipped.forced();
            let picks = |sampler: &mut Sampler| {
                (0..64)
                    .map(|_| sampler.sample(&free, None).unwrap())
                    .collect::<Vec<u32>>()
            };
            assert_eq!(picks(&mut sampled), picks(&mut skipped));
        }
    }

    #[test]
    fn sampling_under_a_grammar_only_draws_allowed_tokens() {
        let mut constraint = constraint("root ::= \"a\" [bc]+");
        constraint.accept(0).unwrap();
        let logits = [5.0, 1.0, 1.0, 5.0, 5.0, 5.0];
        let mut sampler = Sampler::new(params(0.8, 1));
        let mut seen = [0usize; 6];
        for _ in 0..400 {
            seen[sampler.sample(&logits, Some(&constraint)).unwrap() as usize] += 1;
        }
        assert_eq!([seen[0], seen[3], seen[4], seen[5]], [0; 4]);
        assert!(seen[1] > 150 && seen[2] > 150, "{seen:?}");
    }

    #[test]
    fn truncation_is_off_by_default_and_cuts_when_asked() {
        let ids = |candidates: &[(u32, f32)]| candidates.iter().map(|c| c.0).collect::<Vec<_>>();
        let start: Vec<(u32, f32)> = [1.0f32, 3.0, 2.0, 0.0, 3.0]
            .iter()
            .enumerate()
            .map(|(id, &logit)| (id as u32, logit))
            .collect();

        // The defaults change nothing, not even the order.
        let defaults = SamplerParams::default();
        let mut candidates = start.clone();
        top_k(&mut candidates, defaults.top_k);
        top_p(&mut candidates, defaults.top_p);
        min_p(&mut candidates, defaults.min_p);
        assert_eq!(candidates, start);

        let mut candidates = start.clone();
        top_k(&mut candidates, 3);
        assert_eq!(ids(&candidates), [1, 4, 2]);

        // Probabilities are e^3 : e^3 : e^2 : e : 1 over about 51.3, so
        // the top two hold 0.78 and the top three 0.93.
        let mut candidates = start.clone();
        top_p(&mut candidates, 0.75);
        assert_eq!(ids(&candidates), [1, 4]);
        let mut candidates = start.clone();
        top_p(&mut candidates, 0.9);
        assert_eq!(ids(&candidates), [1, 4, 2]);

        // min_p 0.2 keeps logits within ln(5) = 1.61 of the best.
        let mut candidates = start.clone();
        min_p(&mut candidates, 0.2);
        assert_eq!(ids(&candidates), [1, 2, 4]);

        // And through the sampler: with top_k 1 a draw is the argmax.
        let mut sampler = Sampler::new(SamplerParams {
            temperature: 1.0,
            top_k: 1,
            ..SamplerParams::default()
        });
        let logits: Vec<f32> = start.iter().map(|c| c.1).collect();
        for _ in 0..50 {
            assert_eq!(sampler.sample(&logits, None), Some(1));
        }
    }
}
