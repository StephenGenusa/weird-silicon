# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Pure-Python reference semantics of the ShaperNet state machine.

The font is compiled from a "spec" (plain dict / JSON):

    n_classes  : [C_0, C_1, ...]             one entry per word-class channel
    vocab      : {word: [c_0, c_1, ...]}     class of the word in every channel;
                                             class id C_k means "out of vocabulary"
    chains     : ordered list of recurrent heads
                 {name, n_states, init, src, table}
                 src == "W<k>" -> table[state][class in channel k]   (C_k + 1 columns)
                 src == name   -> table[state][new state of an earlier head]
    readout    : {labels: [...], inputs: [head names], table}
                 one input  -> table[state]            (label index)
                 two inputs -> table[state_1][state_2] (the inputs are the last two heads)

(An older single-channel form with integer n_classes, src "W" and a flat readout table
is accepted too and upgraded on load.)

`expected_glyphs` predicts the exact glyph sequence a conforming OpenType shaper must
produce for a text, including every hidden state carrier. The verification scripts
compare this prediction with HarfBuzz and CoreText glyph by glyph.
"""
import re
import unicodedata

from glyphs import glyph_name

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
TRIGGER = "=>"
ASCII = [chr(c) for c in range(0x20, 0x7F)]

# Extra code points routed to existing glyphs (typographic quotes, dashes, nbsp).
EXTRA_CMAP = {
    0x2019: "'", 0x2018: "'", 0x02BC: "'", 0x201C: '"', 0x201D: '"',
    0x2013: "-", 0x2014: "-", 0x2212: "-", 0x00A0: " ", 0x2026: ".", 0x0009: " ",
    # letters without a canonical decomposition, folded to the nearest plain letter
    0x00E6: "a", 0x00C6: "A", 0x0153: "o", 0x0152: "O", 0x00F8: "o", 0x00D8: "O", 0x00DF: "s",
    0x00F0: "d", 0x00D0: "D", 0x00FE: "t", 0x00DE: "T", 0x0142: "l", 0x0141: "L", 0x0111: "d", 0x0110: "D",
}


def _fold_letter(cp):
    ch = chr(cp)
    d = unicodedata.normalize("NFKD", ch)
    base = "".join(c for c in d if not unicodedata.combining(c))
    if len(base) == 1 and base.isascii() and base.isalpha() and base != ch:
        return base
    return None


def build_cmap():
    """Unicode code point -> ASCII character whose glyph is used."""
    cmap = {ord(c): c for c in ASCII}
    cmap.update(EXTRA_CMAP)
    for cp in list(range(0x00C0, 0x0180)):
        b = _fold_letter(cp)
        if b:
            cmap[cp] = b
    return cmap


CMAP = build_cmap()


def normalize_text(s):
    """Dataset-side cleanup: fold to characters the font knows, undo PTB tokenisation."""
    s = s.replace("-lrb-", "(").replace("-rrb-", ")").replace("-LRB-", "(").replace("-RRB-", ")")
    s = s.replace("``", '"').replace("''", '"').replace("\\/", "/").replace("\\*", "*")
    out = []
    for ch in s:
        cp = ord(ch)
        if cp in CMAP:
            out.append(CMAP[cp])
        elif ch in "\t\r\n":
            out.append(" ")
        else:
            d = unicodedata.normalize("NFKD", ch)
            d = "".join(c for c in d if ord(c) in CMAP)
            out.append("".join(CMAP[ord(c)] for c in d) if d else " ")
    s = "".join(out)
    s = re.sub(r"\s+", " ", s).strip()
    # re-attach clitics split by the treebank tokeniser: "does n't" -> "doesn't"
    s = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s)
    s = re.sub(r" ([,.!?;:])", r"\1", s)
    s = re.sub(r"\( ", "(", s)
    s = re.sub(r" \)", ")", s)
    s = s.replace(TRIGGER, "= >")   # the trigger sequence must not occur inside data
    return s


def upgrade_spec(spec):
    """Return the spec in the general multi-channel form (no-op if it already is)."""
    if isinstance(spec["n_classes"], list):
        return spec
    out = dict(spec)
    out["n_classes"] = [spec["n_classes"]]
    out["vocab"] = {w: [c] for w, c in spec["vocab"].items()}
    out["chains"] = [dict(ch, src="W0" if ch["src"] == "W" else ch["src"]) for ch in spec["chains"]]
    out["readout"] = dict(spec["readout"], inputs=[spec["chains"][-1]["name"]])
    return out


def tokenize(text):
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def word_classes(spec, text):
    """Per word: tuple of class ids, one per channel."""
    oov = tuple(spec["n_classes"])
    vocab = spec["vocab"]
    return [tuple(vocab[w]) if w in vocab else oov for w in tokenize(text)]


def step(spec, state, classes):
    """One word: new state list from the previous state list and the word's class tuple."""
    chains = spec["chains"]
    names = [c["name"] for c in chains]
    new = list(state)
    for i, ch in enumerate(chains):
        src = ch["src"]
        x = classes[int(src[1:])] if is_channel(src) else new[names.index(src)]
        new[i] = ch["table"][state[i]][x]
    return new


def is_channel(src):
    return src[0] == "W" and src[1:].isdigit()


def init_state(spec):
    return [ch["init"] for ch in spec["chains"]]


def readout(spec, state):
    """Label index for a state list."""
    r = spec["readout"]
    t = r["table"]
    names = [c["name"] for c in spec["chains"]]
    for name in r["inputs"]:
        t = t[state[names.index(name)]]
    return t


def run_states(spec, class_tuples):
    state = init_state(spec)
    trace = []
    for c in class_tuples:
        state = step(spec, state, c)
        trace.append(tuple(state))
    return trace


def predict(spec, text):
    """Label index for `text` (the words before a trigger); None if no word at all."""
    trace = run_states(spec, word_classes(spec, text))
    if not trace:
        return None
    return readout(spec, trace[-1])


def is_letter(ch):
    return ch.isascii() and ch.isalpha()


def w_glyph(channel, cls, n_classes):
    return "w%d.oov" % channel if cls == n_classes else "w%d.%03d" % (channel, cls)


def expected_glyphs(spec, text):
    """Exact glyph-name sequence a conforming shaper must output for `text`."""
    n_classes = spec["n_classes"]
    oov = tuple(n_classes)
    vocab = spec["vocab"]
    chains = spec["chains"]
    labels = spec["readout"]["labels"]

    chars = [CMAP.get(ord(c)) for c in text]          # None -> .notdef
    n = len(chars)
    # stage 0: apostrophe flanked by letters is a word-internal connector
    letterlike = []
    for i, c in enumerate(chars):
        if c is None:
            letterlike.append(False)
        elif is_letter(c):
            letterlike.append(True)
        elif c == "'" and 0 < i < n - 1 and chars[i - 1] and chars[i + 1] \
                and is_letter(chars[i - 1]) and is_letter(chars[i + 1]):
            letterlike.append(True)
        else:
            letterlike.append(False)

    out = []
    state = None                 # None = no carrier group since start / last trigger
    word = []
    i = 0
    while i < n:
        c = chars[i]
        if letterlike[i]:
            word.append(c)
            out.append("quotesingle.mid" if c == "'" else glyph_name(c))
            i += 1
            continue
        if word:
            w = "".join(word).lower()
            word = []
            cls = tuple(vocab[w]) if w in vocab else oov
            state = step(spec, state if state is not None else init_state(spec), cls)
            for k, ck in enumerate(cls):
                out.append(w_glyph(k, ck, n_classes[k]))
            for k, ch in enumerate(chains):
                out.append("h%s.%03d" % (ch["name"], state[k]))
        if c == "=" and i + 1 < n and chars[i + 1] == ">":
            if state is None:
                out.append("trig")
            else:
                out.append("badge." + labels[readout(spec, state)])
            state = None
            i += 2
            continue
        out.append(".notdef" if c is None else glyph_name(c))
        i += 1
    return out


def visible_text(glyphs):
    """Drop hidden carriers from a glyph list (what the reader actually sees)."""
    return [g for g in glyphs if not is_carrier(g)]


def is_carrier(g):
    return "." in g and (g[0] == "h" or (g[0] == "w" and g[1:2].isdigit()))


def load_spec(path):
    import json
    with open(path) as f:
        return upgrade_spec(json.load(f))
