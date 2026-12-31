# RFC-0010: Tokenizer and chat templates

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M3

## Summary

The tokenizer implements the subset of `tokenizer.json` that the supported model families use: byte-level BPE with an optional NFC normalizer and three pre-tokenizer kinds. Any other component is an error, never an approximation. Chat formatting uses built-in formatters selected by the digest of the checkpoint's template, not a template interpreter.

## Motivation

PRD milestone M3 requires 100 percent agreement with Hugging Face token ids on a multilingual and code suite. PRD section 6 lists tokenizer mismatch as a key risk because it "silently garbles outputs".

The reference tokenizers differ in ways that matter:

| | SmolLM2-135M-Instruct | Qwen2.5-0.5B-Instruct |
|---|---|---|
| Normalizer | none | NFC |
| Pre-tokenizer | `Digits(individual)` then `ByteLevel(use_regex: true)` | `Split(Regex, Isolated)` then `ByteLevel(use_regex: false)` |
| Vocabulary, merges | 49,152 and 48,900 | 151,643 and 151,387 |
| Added tokens | 17 | 22 |

## Goals

- Exact id equality with the `tokenizers` library on the committed suite.
- Encoding time linear in input length for ordinary text, with no quadratic worst case in merging.
- Correct streaming decode when a character spans tokens.

## Non-Goals

- Unigram, WordPiece, `byte_fallback`, BPE dropout, truncation, padding, and training.
- A Jinja interpreter. Tool-calling templates.

## Proposed Design

### Interface

```blood
namespace bt.hub

pub struct Tokenizer { priv model: BpeModel, priv pre: Vec<PreTokenizer>, priv nfc: bool, priv added: Vec<AddedToken> }

pub enum PreTokenizer { Digits, Split { pattern: regex.PcreMatcher }, ByteLevelRegex { pattern: regex.PcreMatcher } }

pub struct AddedToken { pub id: u32, pub content: str, pub special: bool, pub lstrip: bool, pub rstrip: bool, pub single_word: bool, pub normalized: bool }

/// `ranks` maps a pair of ids to (rank << 32) | merged id.
pub struct BpeModel { priv vocab: std.SecureMap<str, u32>, priv pieces: Vec<Vec<u8>>, priv ranks: std.SecureMap<u64, u64> }

@derive(Show, Eq) pub enum TokenizeError {
    PatternBudget { at: u64 }
    UnknownId { id: u32 }
}

pub fn Tokenizer.from_json(text: str) -> Tokenizer fails { LoadError }
pub fn Tokenizer.encode(t: Tokenizer, text: str) -> Vec<u32> fails { TokenizeError }
pub fn Tokenizer.decode(t: Tokenizer, ids: [u32], skip_special: bool) -> str fails { TokenizeError }
pub fn Tokenizer.token_to_id(t: Tokenizer, token: str) -> Option<u32>

/// Holds back bytes until they complete a UTF-8 character.
pub struct StreamDecoder { priv held: Vec<u8> }
pub fn StreamDecoder.new() -> StreamDecoder
pub fn StreamDecoder.push(mut d: StreamDecoder, t: Tokenizer, id: u32) -> str fails { TokenizeError }
pub fn StreamDecoder.finish(mut d: StreamDecoder) -> str
```

### Encoding

1. Split the text at added tokens, matching the longest at each position. All reference added tokens have `normalized: false`, so matching precedes normalization.
2. Apply NFC when configured, using `std.text.decompose`, `combining_class`, and `compose`.
3. Run pre-tokenizers in order, each splitting the pieces of the previous one.
4. Map each byte of a piece to its byte-level character. Internally the tokenizer works on bytes and converts vocabulary strings once at load.
5. Merge: repeatedly apply the lowest-rank adjacent pair, leftmost first on ties. A binary heap of candidate pairs over a linked list gives `O(n log n)`.

`Digits` isolates each Unicode numeric character. `Split` supports only behavior `Isolated` with `invert: false`.

### Patterns

`ByteLevel(use_regex: true)` uses the GPT-2 pattern. `Split` compiles the pattern from the file. Both run on the first-party `regex` package's PCRE engine, which supports the negative lookahead `\s+(?!\S)`. A probe reproduced the expected splits for both reference patterns, including Unicode whitespace. Only the `try_*` functions are used: the plain ones report "no match" when the step budget runs out, which would silently change token ids.

### Decoding

Concatenate the bytes of each token, then convert to text with invalid sequences replaced by U+FFFD, as the Hugging Face byte-level decoder does. `StreamDecoder` withholds an incomplete trailing sequence of at most three bytes. The concatenation of all streamed strings equals the batch decode of the same ids.

### Merge formats

Merges appear as `"a b"` strings in both reference files and as `["a", "b"]` arrays in files written by newer tools. Both parse. A merge naming a token missing from the vocabulary is `BadTokenizer`.

### Chat templates

```blood
namespace bt.hub

@derive(Copy, Eq, Show) pub enum Role { System, User, Assistant }
pub struct Message { pub role: Role, pub content: str }

@derive(Copy, Eq, Show) pub enum ChatFormat { SmolLm2, Qwen25 }

pub fn ChatFormat.detect(template: str) -> Option<ChatFormat>
pub fn ChatFormat.render(f: ChatFormat, messages: [Message], add_generation_prompt: bool) -> str
```

`detect` compares the SHA-256 of the `chat_template` string with a committed table. Both formats are ChatML; they differ in the default system message. An unknown template is `UnsupportedTokenizer { component: "chat_template" }`, and the CLI tells the user to pass `--raw`.

Message content is inserted verbatim, as the reference templates do. Content containing `<|im_end|>` therefore encodes to a control token. The [security specification](../spec/06-security.md#prompt-content) covers this.

### Failure modes

| Failure | Response |
|---|---|
| Unsupported normalizer, pre-tokenizer, model, or flag | `UnsupportedTokenizer` naming the component and value |
| Vocabulary ids not unique, or at or above the model's `vocab_size` | `BadTokenizer` |
| Regex step budget exhausted | `PatternBudget` with the byte position |
| Id outside the vocabulary on decode | `UnknownId`. Model vocabularies can exceed the tokenizer's: Qwen2.5 has 151,936 rows and 151,665 tokens |

## Alternatives Considered

- **Hand-written scanners for the two known patterns.** Faster and free of regex limits. Rejected for v0.1: `tokenizer.json` carries the pattern as data, and a scanner would silently diverge if a checkpoint changed it. It remains an option if profiling shows the regex dominates.
- **Interpret Jinja.** Handles every checkpoint. Rejected: an interpreter for untrusted templates is a large attack surface for two formats that differ in one string.
- **Greedy longest-match encoding.** Simpler. Rejected: it does not equal BPE.

## Drawbacks

- New checkpoints with even a cosmetic template change need a table entry.
- The regex package carries Unicode 16 tables while `std` carries Unicode 18. RISK: characters added in between may classify differently from the reference. Resolved: the suite records Unicode 18.0.0, and a sweep of 310341 assigned scalars, alone and between letters, found no token-id differences against `tokenizers` 0.23.3 for either checkpoint. The difference list is empty, so no class is overridden.

## Migration / Rollout

Model and merges first, then pre-tokenizers, then normalizer, then streaming, then chat formats. The suite gates each step for the checkpoint it affects.

## Testing Strategy

- Suite: at least 400 strings covering 20 scripts, five programming languages, emoji with joiners, combining marks, mixed newlines, long digit runs, leading and trailing spaces, and embedded added tokens. Goldens come from the pinned `tokenizers` package for both checkpoints. Equality is exact.
- Property: `decode(encode(s))` equals `s` for random valid UTF-8 without a normalizer, and `nfc(s)` with one.
- Property: streamed output equals batch output for random id sequences.
- Property: heap-based merging equals a naive quadratic merger on random byte strings.
- Unit: `"a\u{3000}\u{3000}b"` splits into four pieces under the GPT-2 pattern.
- Chat: rendered text equals `apply_chat_template` output for conversations with and without a system message.
- Adversarial: one megabyte of a single repeated character encodes within the time budget.

## Open Questions

None.

## References

- PRD section 2, milestone M3, section 6.
- Hugging Face `tokenizers` documentation.
- [RFC-0014](RFC-0014-golden-traces-and-differential-testing.md).
