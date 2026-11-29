// Ground-truth dumper: loads the vocab only (no weights, no context) and prints what
// llama.cpp's own tokenizer does. Modes:
//   tokdump MODEL cases  < "<0|1> <hex>" lines   -> JSON lines {hex, parse_special, ids, detok}
//   tokdump MODEL vocab                          -> one line per id: piece(special) piece(!special) attr eog
//   tokdump MODEL split  < "<hex>" lines         -> the pre-tokenizer's words (if exported)
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

// Exported by libllama (src/unicode.h); declared here because the header is not installed.
std::vector<std::string> unicode_regex_split(const std::string & text, const std::vector<std::string> & regex_exprs, bool byte_encode);
// LLAMA_VOCAB_PRE_TYPE_GPT4O, copied from src/llama-vocab.cpp.
static const char * GPT4O = "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static std::string unhex(const std::string & h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) out.push_back((char) std::stoi(h.substr(i, 2), nullptr, 16));
    return out;
}
static void puthex(const std::string & s) {
    for (unsigned char c : s) printf("%02x", c);
}
static std::string piece(const llama_vocab * v, llama_token t, bool special) {
    std::string buf(256, '\0');
    int n = llama_token_to_piece(v, t, buf.data(), (int) buf.size(), 0, special);
    if (n < 0) { buf.resize(-n); n = llama_token_to_piece(v, t, buf.data(), (int) buf.size(), 0, special); }
    buf.resize(n);
    return buf;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * v = llama_model_get_vocab(model);
    std::string mode = argv[2];
    if (mode == "vocab") {
        int n = llama_vocab_n_tokens(v);
        printf("# n=%d bos=%d eos=%d eot=%d pad=%d nl=%d sep=%d add_bos=%d add_eos=%d\n", n, llama_vocab_bos(v),
               llama_vocab_eos(v), llama_vocab_eot(v), llama_vocab_pad(v), llama_vocab_nl(v), llama_vocab_sep(v),
               (int) llama_vocab_get_add_bos(v), (int) llama_vocab_get_add_eos(v));
        for (int i = 0; i < n; i++) {
            puthex(piece(v, i, true)); printf(" ");
            std::string p = piece(v, i, false);
            if (p.empty()) printf("-"); else puthex(p);
            printf(" %d %d %d\n", (int) llama_vocab_get_attr(v, i), (int) llama_vocab_is_eog(v, i), (int) llama_vocab_is_control(v, i));
        }
        return 0;
    }
    if (mode == "split") {
        std::string line;
        while (std::getline(std::cin, line)) {
            std::string text = unhex(line);
            auto words = unicode_regex_split(text, {GPT4O}, false);
            printf("{\"hex\":\"%s\",\"words\":[", line.c_str());
            for (size_t i = 0; i < words.size(); i++) { printf(i ? ",\"" : "\""); puthex(words[i]); printf("\""); }
            printf("]}\n");
        }
        return 0;
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.size() < 2) continue;
        bool ps = line[0] == '1';
        std::string hex = line.substr(2);
        std::string text = unhex(hex);
        std::vector<llama_token> ids(text.size() + 16);
        // add_special = true, as the server calls it; it changes nothing for this vocab and
        // a second call with false proves that.
        int n = llama_tokenize(v, text.data(), (int) text.size(), ids.data(), (int) ids.size(), true, ps);
        if (n < 0) { ids.resize(-n); n = llama_tokenize(v, text.data(), (int) text.size(), ids.data(), (int) ids.size(), true, ps); }
        ids.resize(n);
        std::vector<llama_token> ids2(text.size() + 16);
        int n2 = llama_tokenize(v, text.data(), (int) text.size(), ids2.data(), (int) ids2.size(), false, ps);
        ids2.resize(n2 < 0 ? 0 : n2);
        if (ids != ids2) { fprintf(stderr, "add_special changed the result for %s\n", hex.c_str()); return 1; }
        std::string detok[2];
        for (int sp = 0; sp < 2; sp++) {
            std::string buf(text.size() * 4 + 64, '\0');
            int m = llama_detokenize(v, ids.data(), (int) ids.size(), buf.data(), (int) buf.size(), false, sp == 1);
            if (m < 0) { buf.resize(-m); m = llama_detokenize(v, ids.data(), (int) ids.size(), buf.data(), (int) buf.size(), false, sp == 1); }
            buf.resize(m);
            detok[sp] = buf;
        }
        printf("{\"hex\":\"%s\",\"parse_special\":%s,\"ids\":[", hex.c_str(), ps ? "true" : "false");
        for (size_t i = 0; i < ids.size(); i++) printf(i ? ",%d" : "%d", ids[i]);
        printf("],\"detok\":\""); puthex(detok[1]);
        printf("\",\"detok_plain\":\""); puthex(detok[0]);
        printf("\"}\n");
    }
    return 0;
}
