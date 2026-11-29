#!/usr/bin/env python3
"""Deterministic tokenizer corpus. Prints one hex string per line (the input bytes);
every string is tokenized with parse_special on and off. Fixed seed: same output every run."""
import random, sys

rnd = random.Random(20261129)
out = []
seen = set()
def add(b):
    if isinstance(b, str):
        b = b.encode('utf-8', 'surrogatepass')
    if b not in seen:
        seen.add(b); out.append(b)

def enc(cp):
    if cp < 0x80: return bytes([cp])
    if cp < 0x800: return bytes([0xC0 | cp >> 6, 0x80 | cp & 0x3F])
    if cp < 0x10000: return bytes([0xE0 | cp >> 12, 0x80 | (cp >> 6) & 0x3F, 0x80 | cp & 0x3F])
    return bytes([0xF0 | cp >> 18, 0x80 | (cp >> 12) & 0x3F, 0x80 | (cp >> 6) & 0x3F, 0x80 | cp & 0x3F])

SPECIALS = ['<|unused|>', '<|endoftext|>', '<|message_user|>', '<|message_model|>', '<|message_system|>',
            '<|message_tool|>', '<|content_text|>', '<|content_image|>', '<|content_model_end_sampling|>',
            '<|content_thinking|>', '<|end_message|>', '<|content_tool_error|>', '<|content_xml|>',
            '<|begin_of_text|>', '<|content_invoke_tool_json|>', '<|content_invoke_tool_text|>',
            '<|unused_200054|>', '<|unused_200007|>', '<|unused_200056|>']

# ---- 1. the spec's tricky cases ----
add('')
for s in [
    "Hello, world! It's 2024-12345 and 3.14159; I'LL don'T we've",
    "  two leading, three   inside, trailing   ",
    "line1\r\nline2\n\n\n  indented\t\ttabs \n \nend.\n",
    "écoleÉCOLE ÀB HTTPServer camelCaseXMLParser Ünïcödé naïve",
    "日本語のテキスト、中文字符。한국어 ١٢٣٤٥ ⅧⅨ ½² １２３４",
    "e\u0301 a\u0300b \u0301X \u0301 👨\u200d👩\u200d👧 🇱🇻 ✈\ufe0f ok",
    "a\u00a0b\u2028c\u0085d\u3000 e\u200bf\u00a0\u00a0g",
    '{"name":"get_weather","args":{"city":"Rīga","n":1234567,"ok":true,"x":[1.5e-3,null]}}',
    "<|message_user|><|content_text|>Hi<|end_message|><|message_model|> <|unused_200054|><|endoftext|><|end_mess",
    "path/to//file.rs:42\n//comment\n/* x */ !!!\n/\nhttps://example.com/a?b=c&d=%20 ...word .Word",
    "    def f(x):\n        return x**2  # comment\n\n\n",
    " ", "\n", "CR LF FF HT [CR] xCRy", "a\\nb literal backslash-n \\t \\\\ \\x41 \\\" end",
]:
    add(s)
add(bytes.fromhex('6f6b20fffe20c32820e28220eda08020c0af20f490808020f09f98'))

# ---- 2. every ASCII byte alone, between letters, between spaces, doubled ----
for b in range(128):
    c = bytes([b])
    add(c); add(b'a' + c + b'b'); add(b' ' + c + b' '); add(c + c); add(c + b'A'); add(b'1' + c + b'2'); add(b'A' + c + c + b'a')
for b in range(128, 256):
    c = bytes([b])
    add(c); add(b'a' + c + b'b'); add(b' ' + c)

# ---- 3. prose, code, JSON ----
PROSE = """The quick brown fox jumps over the lazy dog. It wasn't the first time, and it won't be the last!
"Why," she asked, "don't you just call them?" He'd thought about it; they'd said they'll come at 10:30 a.m.
In 1999 the company's revenue was $1,234,567.89 (up 12.5% year-over-year), i.e. roughly 1.2e6 dollars.
E-mail me at someone@example.com or visit https://example.org/path/to/page.html?query=1&x=y#frag -- thanks.
I'M SHOUTING NOW. WE'RE ALL SHOUTING. YOU'LL SEE, THEY'D'VE TOLD US. DON'T. CAN'T. IT'S. I'D. I'VE.
McDonald's iPhone eBay NASA's HTTPSConnection getHTTPResponseCode XMLHttpRequest snake_case_name kebab-case-name
Tabs\there\tand\tthere.  Double  spaces.   Triple   spaces.\tMixed \t whitespace \n and trailing space 
"""
CODE = """fn main() {
    let mut v: Vec<u32> = Vec::with_capacity(1_000);
    for i in 0..10 { v.push(i * 2); }
    println!("{:?} {}", v, 0xDEADBEEFu64 as f64 / 3.0e-7);
}

#include <stdio.h>
int main(int argc, char **argv) { /* comment */ return argc > 1 ? 0 : -1; } // done

def tokenize(text: str, *, parse_special: bool = False) -> list[int]:
\tif not text:
\t\treturn []
    return [ord(c) for c in text]  # mixed indentation

SELECT a.id, COUNT(*) AS n FROM t1 a JOIN t2 b ON a.id=b.id WHERE a.x>=10 AND b.y!='z' GROUP BY 1;
<div class="a b" id='c'><!-- comment --><p>Hello&nbsp;world</p><br/></div>
$ curl -sS -X POST 'http://127.0.0.1:8080/v1/chat' -H "Content-Type: application/json" -d @body.json | jq '.x[0]'
C:\\Users\\name\\file.txt  ~/dev/src/*.rs  ../a/b/../c//d/  a/b/c\n/\n//\n
"""
JSONS = [
    '{"a":1,"b":[true,false,null],"c":{"d":"e\\n\\t\\"q\\"","f":-1.5e+10}}',
    '{\n  "name": "get_weather",\n  "arguments": {\n    "city": "Rīga",\n    "days": 3\n  }\n}\n',
    '[{"id":0,"v":0.001},{"id":1,"v":123456789012345678901234567890},{"id":2,"v":"\\u00e9\\ud83d\\ude00"}]',
    '{"tool_calls":[{"type":"function","function":{"name":"f","arguments":"{\\"x\\": 1}"}}]}',
]
for t in (PROSE, CODE):
    add(t)
    for l in t.split('\n'):
        add(l); add(l + '\n'); add(' ' + l); add(l.upper()); add(l.lower())
    ws = t.split(' ')
    for i in range(0, len(ws) - 3, 2):
        add(' '.join(ws[i:i + 4]))
for j in JSONS:
    add(j); add(j.replace(' ', '')); add(j + '\n')

# ---- 4. digits ----
for n in range(1, 14):
    d = ''.join(rnd.choice('0123456789') for _ in range(n))
    for f in ('%s', ' %s', 'x%s', '%sx', '%s %s', '%s.%s', '-%s', '$%s,000', '%s\n', '(%s)', 'v%s.%s', '%s%%'):
        add(f.replace('%s', d).replace('%%', '%'))
add('0' * 300); add('1234567890' * 40); add('١٢٣٤٥٦٧٨٩٠' * 5 + '12½²３'); add('1²3⁴5 ①②③④ Ⅳ ⅓⅔ ९८७६')

# ---- 5. whitespace and newline shapes ----
WSCH = [' ', '\t', '\n', '\r', '\x0b', '\x0c', '\u00a0', '\u2028', '\u3000', '\u0085', '\u2003']
for n in range(1, 9):
    for c in (' ', '\t', '\n', '\r', '\r\n', '\x0b', '\u00a0'):
        add(c * n); add('a' + c * n + 'b'); add(c * n + 'a'); add('a' + c * n); add('.' + c * n + '.'); add('1' + c * n + '2'); add('a' + c * n + '.')
for _ in range(250):
    n = rnd.randint(1, 10)
    w = ''.join(rnd.choice(WSCH[:6] if rnd.random() < 0.7 else WSCH) for _ in range(n))
    add(rnd.choice(['', 'a', '.', '1', 'Ab', 'é']) + w + rnd.choice(['', 'b', '!', '2', 'Xy', '/', '日']))

# ---- 6. contractions ----
SUF = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
for s in SUF:
    variants = {s, s.upper(), s.capitalize(), s[0] + s[1].upper() + s[2:], s[:-1] + s[-1].upper()}
    for v in sorted(variants):
        for stem in ('it', 'IT', 'It', 'iT', 'é', 'É', 'x', '1', '', ' ', '日本', 'don', 'DON'):
            add(stem + v); add(stem + v + 'x'); add(' ' + stem + v + ' ok'); add(stem + v + v)
for s in ["I'm you're he's she'd we've they'll don't", "I'M YOU'RE HE'S SHE'D WE'VE THEY'LL DON'T", "'tis 'twas rock'n'roll o'clock y'all'd've",
          "it''s it'ss it's's 's 't 're ''' a'b'c' x'S'T", "l'été d'accord qu'il aujourd'hui", "it\u2019s don\u2019t (curly)", "A'sB'tC'reD'veE'mF'llG'd"]:
    add(s)

# ---- 7. scripts ----
SCRIPTS = [
    "Ça va très bien, señor! Über naïve façade — æther œuvre ß ÆON ÐÞ ¿Qué? ¡Sí! «guillemets» 10 °C ±5 µm ×÷ ¼½¾ ©®™ §¶",
    "Привет, мир! Это тест. ЗАГЛАВНЫЕ и строчные буквы, ёлка, Ёж, 123 рубля, д'Артаньян",
    "Καλημέρα κόσμε! ΑΒΓΔ αβγδ ά έ ή ί ό ύ ώ ς Σίσυφος",
    "日本語のテキストです。漢字、ひらがな、カタカナ、ｈａｌｆ　ｗｉｄｔｈ。「引用」と（括弧）！？",
    "中文文本，简体与繁體。价格：￥１２３．４５，百分之五十。",
    "한국어 텍스트입니다. 한글과 漢字, 그리고 English 섞어 쓰기.",
    "مرحبا بالعالم! هذا نص عربي، مع أرقام ١٢٣ و 456 وتشكيل: مُحَمَّد",
    "שלום עולם! עִבְרִית עם ניקוד",
    "हिन्दी पाठ: नमस्ते दुनिया। क्षत्रिय ज्ञान १२३",
    "ภาษาไทย สวัสดีชาวโลก ๑๒๓ น้ำ",
    "Tiếng Việt: Xin chào thế giới! Đặng Thị Hồng",
    "Emoji: 😀😃😄 👍🏽 👨‍👩‍👧‍👦 🏳️‍🌈 🇱🇻🇯🇵 ✈️ ☺︎ ☺️ 1️⃣ #️⃣ 🧑🏿‍🚀 ❤️‍🔥 🫠",
    "Combining: e\u0301 E\u0301 a\u0308\u0304 n\u0303 \u0301\u0302\u0303 x\u20dd o\u0338 A\u030a Z\u0351\u0352a\u0353lg\u0354o",
    "Math: ∀x∈ℝ, ∃y: x²+y²≤1 ⇒ |x|≤1; ∑ᵢ aᵢ → ∞; 𝔸𝕓𝒸 𝟙𝟚𝟛 ℵ₀",
    "Latvian: Rīga, Jūrmala, ķirbis, ģimene, ļoti, šņukstēt, ŽAGARS ČAKSTE",
    "zero\u200bwidth\u200cjoin\u200der\ufeffbom\u2060wj soft\u00adhyphen ltr\u200emark",
    "private\ue000use \U000f0000 \U0010ffff nonchar\uffff \ufffd repl unassigned\u0378 \U000e0041tag",
    "Georgian ქართული, Armenian Հայերեն, Ethiopic አማርኛ, Cherokee ᏣᎳᎩ, Tamil தமிழ், 𐍈 Gothic, 𓀀 hieroglyph",
    "ǅ ǈ ǋ ǲ titlecase, ʰ ʱ modifiers, ª º ordinal, ⅰⅱⅲ roman, ㊀㊁ circled, 〇 zero",
]
for s in SCRIPTS:
    add(s); add(s.upper()); add(s.lower()); add(s + '\n'); add(' ' + s)
    ws = s.split(' ')
    for w in ws:
        add(w); add(' ' + w); add(w + 'A'); add('a' + w); add(w + 'ABC' + w); add('ABC' + w + 'abc')

# ---- 8. special tokens in text ----
for s in SPECIALS:
    add(s); add(' ' + s + ' '); add('a' + s + 'b'); add(s + s); add(s[:-1]); add(s[1:]); add(s.upper()); add('  ' + s + '\n\n' + s + '  ')
    add('text  ' + s + '  text'); add('line\n' + s + '\nline'); add(s.replace('|', '| ')); add('<' + s + '>'); add('<|' + s + '|>')
add('<|message_system|><|content_text|>You are helpful.<|end_message|><|message_user|><|content_text|>What\'s 2+2?<|end_message|><|message_model|><|content_thinking|>')
add('<|message_user|><|content_image|><|unused_200054|><|end_message|><|message_user|><|content_text|>Describe.<|end_message|><|message_model|>')
add('<|message_model|><|content_invoke_tool_json|>{"name":"f","arguments":{}}<|end_message|><|message_tool|><|content_text|>ok<|end_message|>')
add('<|unused_200006|> <|unused_199999|> <|unused_200058|> <|unused_2000540|> <|unused_20005|> <|unused_|> <||> <|> |> <| <|x|>')
add('<|end_message|<|end_message|>|> <|<|end_message|>end_message|>')
for _ in range(200):
    parts = []
    for _ in range(rnd.randint(1, 7)):
        r = rnd.random()
        if r < 0.45: parts.append(rnd.choice(SPECIALS))
        elif r < 0.55: s = rnd.choice(SPECIALS); parts.append(s[:rnd.randint(1, len(s) - 1)])
        elif r < 0.65: s = rnd.choice(SPECIALS); parts.append(s[rnd.randint(1, len(s) - 1):])
        else: parts.append(rnd.choice(['Hi', ' ', '\n', '  ', ' a ', 'x\n\n', '1234', "it's", '.', ' é', '日本', '<', '|', '>', '<|', '|>', '\t', 'A B', ' \n ']))
    add(''.join(parts))

# ---- 9. class-level fuzz over a mixed alphabet ----
LET = list('abstlervmdABSTLERVMDxyzXYZ') + list('éÉßЖжλΣ日本한عאĀā')
MARK = ['\u0301', '\u0300', '\ufe0f', '\u093e', '\u20e3', '\u0308']
NUM = list('0123456789') + list('٣²½Ⅷ３')
SYM = list('€✈😀→+<|>~^`$=') + ['\U0001f1f1']
PUN = list('«»。、—!.,()[]{}?;:"#%&*-_@/\\')
OTH = ['\u200d', '\u200b', '\x00', '\x1f', '\x7f', '\ue000', '\u0378', '\x01', '\x1c', '\U000e0041']
WSP = [' ', ' ', ' ', '\t', '\n', '\n', '\r', '\x0b', '\x0c', '\u00a0', '\u2028', '\u3000']
APO = ["'", "'", "'s", "'S", "'re", "'RE", "'ll", "'Ll", "'ve", "'m", "'d", "'T", "'"]
CLASSES = [LET, LET, LET, MARK, NUM, SYM, PUN, OTH, WSP, WSP, APO]
for _ in range(1600):
    n = rnd.randint(1, 40)
    cls = rnd.sample(CLASSES, rnd.randint(2, len(CLASSES)))
    add(''.join(rnd.choice(rnd.choice(cls)) for _ in range(n)))
# the spec's collapsed alphabet, as real characters
ALPHA = list('abstleABSLervmdD12 \n\r\t\x0b./\'\'<|') + ['é', 'Ж', '\u0301', '٣', '\u200d', '€', '«', '\x00', '\x1f', '\x7f', ' ', ' ']
for _ in range(1200):
    add(''.join(rnd.choice(ALPHA) for _ in range(rnd.randint(1, 14))))

# ---- 10. random code points from every plane, encoded surrogates included ----
for _ in range(300):
    n = rnd.randint(1, 12)
    add(b''.join(enc(rnd.randrange(0x110000)) for _ in range(n)))
for _ in range(100):
    add(b''.join(enc(rnd.randrange(0x3000)) if rnd.random() < 0.7 else bytes([rnd.randrange(0x20, 0x7f)]) for _ in range(rnd.randint(1, 20))))
for cp in (0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xd800, 0xdbff, 0xdc00, 0xdfff, 0xe000, 0xfffd, 0xfffe, 0xffff, 0x10000, 0x10ffff):
    add(enc(cp)); add(b'a' + enc(cp) + b'b'); add(b' ' + enc(cp) + b'A')

# ---- 11. invalid UTF-8 ----
for h in ['ff', 'fe', 'c0', 'c1', 'c080', 'c1bf', 'c2', 'c220', 'e0', 'e080', 'e08080', 'e09f80', 'e0a0', 'e282', 'e28220', 'ed', 'eda0', 'edbfbf',
          'f0', 'f08080', 'f0808080', 'f08fbfbf', 'f09f98', 'f09f9820', 'f4908080', 'f5808080', 'f7bfbfbf', 'f888808080', 'fc8480808080',
          '80', 'bf', '8080', '61806280', 'c3c3a9', 'e2e282ac', 'f0f09f9880', 'c3a9c3', '41c342', 'efbfbd', 'efbfbdefbfbd', 'efbf', 'efbbbf61']:
    b = bytes.fromhex(h)
    add(b); add(b'ok ' + b + b' ok'); add(b + b'A'); add(b'a' + b)
for _ in range(250):
    n = rnd.randint(1, 16)
    add(bytes(rnd.choice([rnd.randrange(256), rnd.randrange(0x80, 0x100), rnd.randrange(0x20, 0x7f), 0xc3, 0xe2, 0xf0, 0x80, 0xa9, 0x20]) for _ in range(n)))
for _ in range(100):
    s = rnd.choice(SCRIPTS).encode()
    a = rnd.randrange(len(s)); b = min(len(s), a + rnd.randint(1, 30))
    add(s[a:b])                      # slices that cut multi-byte characters

# ---- 12. long inputs ----
add(PROSE * 40)
add(CODE * 20)
add('a' * 20000)
add('A' * 5000 + 'a' * 5000 + 'é' * 3000)
add('!?.,' * 5000)
add(' ' * 20000)
add(' \n' * 6000 + '\t' * 3000)
add(SCRIPTS[3] * 300)
add(''.join(SCRIPTS) * 30)
add((SPECIALS[10] + 'x ') * 1500)
add(''.join(rnd.choice(ALPHA) for _ in range(30000)))
add(''.join(rnd.choice(rnd.choice(CLASSES)) for _ in range(30000)))
add('Lorem ipsum dolor sit amet, consectetur adipiscing elit. ' * 700)

for b in out:
    print(b.hex())
sys.stderr.write('%d strings, %d bytes\n' % (len(out), sum(len(b) for b in out)))
