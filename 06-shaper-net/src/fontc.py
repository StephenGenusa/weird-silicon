# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Compile a ShaperNet spec (see refmodel.py) into a standard OpenType font.

Only standard tables are written: CFF outlines, cmap, GDEF, GSUB, COLR/CPAL and
the usual metadata. All inference is expressed with GSUB lookups:

  L0  apostrophe between letters -> word-internal form        (ChainContext F3)
  L1  last letter of a word -> letter + hidden carriers [W0, W1, .., hA, hB, ..]
                                                              (ChainContext F3 + Multiple)
  L2  "=>" -> trigger glyph                                   (Ligature)
  L3  tokenizer: whole word -> learned word class on every W  (ChainContext F2)
  L4+ one lookup per recurrent head: new_state = T[prev_state][input]
      prev_state is read from the *already rewritten* backtrack, so a single
      left-to-right pass is a recurrence                      (ChainContext F2, IgnoreBaseGlyphs)
  Ln  readout: trigger + final state(s) -> label badge        (ChainContext F2, IgnoreBaseGlyphs)
"""
import argparse
import json
import sys
import time

from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.fontBuilder import FontBuilder
from fontTools.otlLib import builder as otl
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.ttLib import newTable
from fontTools.ttLib.tables import otTables as ot

import glyphs as G
from refmodel import ASCII, CMAP, is_channel, upgrade_spec

IGNORE_BASE = 0x0002
SUBTABLE_BUDGET = 52000   # bytes; every 16-bit offset inside one subtable stays in range

BADGE_ADV = 2500
PALETTE = {
    "POS": (0.10, 0.62, 0.30, 1.0),
    "NEG": (0.84, 0.16, 0.20, 1.0),
    "_fg": (1.0, 1.0, 1.0, 1.0),
    "_unk": (0.45, 0.47, 0.50, 1.0),
}
EXTRA_LABEL_COLORS = [(0.13, 0.42, 0.85, 1.0), (0.85, 0.55, 0.10, 1.0),
                      (0.50, 0.25, 0.75, 1.0), (0.10, 0.60, 0.62, 1.0)]


# --------------------------------------------------------------------------- outlines

def _badge_shapes(label):
    """Return (background polygon, text rectangles) for a badge glyph."""
    x1, x2, y1, y2, r = 50, BADGE_ADV - 50, -150, 850, 100
    bg = [(x1 + r, y1), (x2 - r, y1), (x2 - r, y1 + r), (x2, y1 + r), (x2, y2 - r), (x2 - r, y2 - r),
          (x2 - r, y2), (x1 + r, y2), (x1 + r, y2 - r), (x1, y2 - r), (x1, y1 + r), (x1 + r, y1 + r)]
    text = label[:3]
    width = len(text) * 600 - 100
    rects, _ = G.text_rects(text, (BADGE_ADV - width) // 2, 100)
    return bg, rects


def _draw_poly(pen, pts, reverse=False):
    if reverse:
        pts = [pts[0]] + pts[:0:-1]
    pen.moveTo(pts[0])
    for p in pts[1:]:
        pen.lineTo(p)
    pen.closePath()


def _charstring(width, draw):
    pen = T2CharStringPen(width, None)
    draw(pen)
    return pen.getCharString()


# --------------------------------------------------------------------------- GSUB helpers

def _lookup(lookup_type, subtables, flag=0, extension=False):
    lk = ot.Lookup()
    lk.LookupFlag = flag
    if extension:
        wrapped = []
        for st in subtables:
            ext = ot.ExtensionSubst()
            ext.Format = 1
            ext.ExtensionLookupType = lookup_type
            ext.ExtSubTable = st
            wrapped.append(ext)
        lk.LookupType = 7
        lk.SubTable = wrapped
    else:
        lk.LookupType = lookup_type
        lk.SubTable = subtables
    lk.SubTableCount = len(lk.SubTable)
    return lk


def _classdef(mapping):
    cd = ot.ClassDef()
    cd.classDefs = dict(mapping)
    return cd


def _record(seq_index, lookup_index):
    rec = ot.SubstLookupRecord()
    rec.SequenceIndex = seq_index
    rec.LookupListIndex = lookup_index
    return rec


def _class_rule(backtrack, input_rest, records):
    r = ot.ChainSubClassRule()
    r.Backtrack = list(backtrack)
    r.Input = list(input_rest)
    r.LookAhead = []
    r.SubstLookupRecord = list(records)
    r.BacktrackGlyphCount = len(r.Backtrack)
    r.InputGlyphCount = len(r.Input) + 1
    r.LookAheadGlyphCount = 0
    r.SubstCount = len(r.SubstLookupRecord)
    return r


def _rule_bytes(rule):
    return 8 + 2 * (len(rule.Backtrack) + len(rule.Input)) + 4 * len(rule.SubstLookupRecord) + 2


def _class_subtable(glyph_map, first_glyphs, backtrack_cd, input_cd, sets, n_input_classes):
    """ChainContextSubst format 2. `sets` maps first-input class -> ordered rule list."""
    st = ot.ChainContextSubst()
    st.Format = 2
    st.Coverage = otl.buildCoverage(set(first_glyphs), glyph_map)
    st.BacktrackClassDef = _classdef(backtrack_cd)
    st.InputClassDef = _classdef(input_cd)
    st.LookAheadClassDef = _classdef({})
    st.ChainSubClassSet = []
    for cls in range(n_input_classes):
        rules = sets.get(cls)
        if not rules:
            st.ChainSubClassSet.append(None)
            continue
        s = ot.ChainSubClassSet()
        s.ChainSubClassRule = rules
        s.ChainSubClassRuleCount = len(rules)
        st.ChainSubClassSet.append(s)
    st.ChainSubClassSetCount = len(st.ChainSubClassSet)
    return st


def _coverage_rule(glyph_map, backtrack, inputs, lookahead, records):
    """ChainContextSubst format 3 (one rule, coverage based)."""
    st = ot.ChainContextSubst()
    st.Format = 3
    st.BacktrackCoverage = [otl.buildCoverage(set(g), glyph_map) for g in backtrack]
    st.InputCoverage = [otl.buildCoverage(set(g), glyph_map) for g in inputs]
    st.LookAheadCoverage = [otl.buildCoverage(set(g), glyph_map) for g in lookahead]
    st.SubstLookupRecord = list(records)
    st.BacktrackGlyphCount = len(st.BacktrackCoverage)
    st.InputGlyphCount = len(st.InputCoverage)
    st.LookAheadGlyphCount = len(st.LookAheadCoverage)
    st.SubstCount = len(st.SubstLookupRecord)
    return st


# --------------------------------------------------------------------------- compiler

def compile_font(spec, out_path, family="ShaperNet", feature_tag="ccmp", version="1.000",
                 use_flags=True, verbose=True):
    t0 = time.time()
    spec = upgrade_spec(spec)
    n_classes = spec["n_classes"]
    n_channels = len(n_classes)
    vocab = spec["vocab"]
    chains = spec["chains"]
    labels = spec["readout"]["labels"]
    n_chains = len(chains)
    group = n_channels + n_chains              # carriers inserted per word: one per channel + one per head
    pos_in_group = {"W%d" % k: k for k in range(n_channels)}
    for k, ch in enumerate(chains):
        pos_in_group[ch["name"]] = n_channels + k

    # ---- glyph inventory
    ascii_names = [G.glyph_name(c) for c in ASCII]
    letters = [c for c in ASCII if c.isalpha()]
    letter_glyphs = [G.glyph_name(c) for c in letters]
    APOS, APOS_MID = "quotesingle", "quotesingle.mid"
    letterlike = letter_glyphs + [APOS_MID]
    w_glyphs = [["w%d.%03d" % (k, c) for c in range(n_classes[k])] for k in range(n_channels)]
    w_oov = ["w%d.oov" % k for k in range(n_channels)]
    chain_blank = {ch["name"]: "h%s.blank" % ch["name"] for ch in chains}
    chain_state = {ch["name"]: ["h%s.%03d" % (ch["name"], s) for s in range(ch["n_states"])] for ch in chains}
    badge = {l: "badge." + l for l in labels}
    TRIG = "trig"
    layer_names = []
    for l in labels + ["_unk"]:
        base = TRIG if l == "_unk" else badge[l]
        layer_names += [base + ".bg", base + ".fg"]

    order = [".notdef"] + ascii_names + [APOS_MID]
    for k in range(n_channels):
        order += [w_oov[k]] + w_glyphs[k]
    for ch in chains:
        order += [chain_blank[ch["name"]]] + chain_state[ch["name"]]
    order += [TRIG] + [badge[l] for l in labels] + layer_names
    assert len(order) == len(set(order)) and len(order) < 65535
    glyph_map = {g: i for i, g in enumerate(order)}

    # ---- outlines (CFF) and metrics
    charstrings, metrics = {}, {}
    hidden = set(w_oov)
    for k in range(n_channels):
        hidden.update(w_glyphs[k])
    for ch in chains:
        hidden.add(chain_blank[ch["name"]])
        hidden.update(chain_state[ch["name"]])
    for g in hidden:
        charstrings[g] = _charstring(0, lambda pen: None)
        metrics[g] = (0, 0)
    for c in ASCII:
        rects = G.rects_for(c)
        charstrings[G.glyph_name(c)] = _charstring(G.ADV, lambda pen, r=rects: G.draw_rects(pen, r))
        metrics[G.glyph_name(c)] = (G.ADV, min([r[0] for r in rects], default=0))
    rects = G.rects_for("'")
    charstrings[APOS_MID] = _charstring(G.ADV, lambda pen, r=rects: G.draw_rects(pen, r))
    metrics[APOS_MID] = (G.ADV, min(r[0] for r in rects))
    nd = [(100, 0, 500, 700)]
    hole = [(200, 100, 400, 600)]
    charstrings[".notdef"] = _charstring(
        G.ADV, lambda pen: (G.draw_rects(pen, nd), G.draw_rects(pen, hole, clockwise=True)))
    metrics[".notdef"] = (G.ADV, 100)
    for l in labels + ["_unk"]:
        base = TRIG if l == "_unk" else badge[l]
        bg, txt = _badge_shapes("?" if l == "_unk" else l)
        if l == "_unk":
            w = 500
            txt, _ = G.text_rects("?", (BADGE_ADV - w) // 2, 100)
        charstrings[base] = _charstring(
            BADGE_ADV, lambda pen, bg=bg, txt=txt: (_draw_poly(pen, bg), G.draw_rects(pen, txt, clockwise=True)))
        charstrings[base + ".bg"] = _charstring(BADGE_ADV, lambda pen, bg=bg: _draw_poly(pen, bg))
        charstrings[base + ".fg"] = _charstring(BADGE_ADV, lambda pen, txt=txt: G.draw_rects(pen, txt))
        for n in (base, base + ".bg"):
            metrics[n] = (BADGE_ADV, 50)
        metrics[base + ".fg"] = (BADGE_ADV, min(r[0] for r in txt))

    fb = FontBuilder(unitsPerEm=G.UPM, isTTF=False)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap({cp: G.glyph_name(c) for cp, c in CMAP.items()})
    ps_name = family.replace(" ", "") + "-Regular"
    fb.setupCFF(ps_name, {"FullName": family, "FamilyName": family, "Weight": "Regular"},
                charstrings, {})
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=G.ASCENT + 100, descent=G.DESCENT)
    fb.setupNameTable({
        "familyName": family, "styleName": "Regular", "psName": ps_name,
        "uniqueFontIdentifier": "%s %s" % (family, version), "fullName": family,
        "version": "Version " + version,
        "licenseDescription": "MIT License",
        "description": "A trained discrete-state recurrent network compiled into GSUB lookups.",
    })
    fb.setupOS2(sTypoAscender=G.ASCENT + 100, sTypoDescender=G.DESCENT, sTypoLineGap=0,
                usWinAscent=G.ASCENT + 100, usWinDescent=-G.DESCENT, sxHeight=500, sCapHeight=700,
                achVendID="SHPR", fsType=0)
    fb.setupPost(isFixedPitch=0)
    font = fb.font

    # ---- COLR v0 / CPAL
    pal, pal_index = [], {}
    def color(name, rgba):
        pal_index[name] = len(pal)
        pal.append(rgba)
    for i, l in enumerate(labels):
        color(l, PALETTE.get(l, EXTRA_LABEL_COLORS[i % len(EXTRA_LABEL_COLORS)]))
    color("_fg", PALETTE["_fg"])
    color("_unk", PALETTE["_unk"])
    layers = {}
    for l in labels + ["_unk"]:
        base = TRIG if l == "_unk" else badge[l]
        layers[base] = [(base + ".bg", pal_index[l]), (base + ".fg", pal_index["_fg"])]
    font["CPAL"] = buildCPAL([pal])
    font["COLR"] = buildCOLR(layers, version=0, glyphMap=glyph_map)

    # ---- GDEF: visible characters are bases, every carrier / badge is class 2
    classes = {g: 1 for g in [".notdef"] + ascii_names + [APOS_MID]}
    for g in order:
        if g not in classes:
            classes[g] = 2
    gdef = newTable("GDEF")
    gdef.table = ot.GDEF()
    gdef.table.Version = 0x00010000
    gdef.table.GlyphClassDef = _classdef(classes)
    gdef.table.AttachList = gdef.table.LigCaretList = gdef.table.MarkAttachClassDef = None
    font["GDEF"] = gdef

    # ---- GSUB
    n_main = 4 + n_chains + 1
    lookups = [None] * n_main
    def add(lk):
        lookups.append(lk)
        return len(lookups) - 1

    boundary = [".notdef"] + [g for g in ascii_names if g not in letter_glyphs]
    carriers = w_oov + [chain_blank[ch["name"]] for ch in chains]

    # aux: one-glyph rewrites called from contextual rules
    l_apos_mid = add(_lookup(1, [otl.buildSingleSubstSubtable({APOS: APOS_MID})]))
    # carriers ride on the last *letter* of a word (not on the following space): some
    # engines give every glyph that belongs to a space character the width of a space
    l_insert = add(_lookup(2, [otl.buildMultipleSubstSubtable({g: [g] + carriers for g in letter_glyphs})]))
    set_w = [[add(_lookup(1, [otl.buildSingleSubstSubtable({w_oov[k]: g})])) for g in w_glyphs[k]]
             for k in range(n_channels)]
    set_state = {}
    for ch in chains:
        nm = ch["name"]
        set_state[nm] = [add(_lookup(1, [otl.buildSingleSubstSubtable({chain_blank[nm]: g})]))
                         for g in chain_state[nm]]
    set_badge = [add(_lookup(1, [otl.buildSingleSubstSubtable({TRIG: badge[l]})])) for l in labels]

    # L0: apostrophe flanked by letters
    lookups[0] = _lookup(6, [_coverage_rule(glyph_map, [letter_glyphs], [[APOS]], [letter_glyphs],
                                            [_record(0, l_apos_mid)])])
    # L1: last letter of a word (a letter followed by a non-letter) -> letter + carriers
    lookups[1] = _lookup(6, [_coverage_rule(glyph_map, [], [letter_glyphs], [boundary],
                                            [_record(0, l_insert)])])
    # L2: trigger
    lookups[2] = _lookup(4, [otl.buildLigatureSubstSubtable({("equal", "greater"): TRIG})])

    # L3: tokenizer. Input classes: letter i (both cases) -> i+1, apostrophe.mid -> 27,
    # blank carrier of word channel k -> 28 + k
    in_cd = {}
    sym_class = {}
    for i in range(26):
        lo, up = chr(97 + i), chr(65 + i)
        in_cd[lo] = in_cd[up] = i + 1
        sym_class[lo] = i + 1
    in_cd[APOS_MID] = 27
    sym_class["'"] = 27
    for k in range(n_channels):
        in_cd[w_oov[k]] = 28 + k
    n_tok_classes = 28 + n_channels
    w_tail = [28 + k for k in range(n_channels)]
    bt_cd = {g: 1 for g in letterlike}
    first_glyphs = letter_glyphs
    # subtable 0: a letter preceded by a letter is not a word start -> matched, nothing done
    ignore_sets = {cls: [_class_rule([1], [], [])] for cls in range(1, 28)}
    tok_subtables = [_class_subtable(glyph_map, letterlike, bt_cd, in_cd, ignore_sets, n_tok_classes)]
    by_first = {}
    for w in sorted(vocab):
        if not (1 <= len(w) <= 40) or not all(c in sym_class for c in w) or w[0] == "'" or w[-1] == "'":
            raise ValueError("word not representable: %r" % w)
        cls = vocab[w]
        # a channel whose class is "out of vocabulary" keeps its blank carrier: no record needed
        recs = [_record(len(w) + k, set_w[k][cls[k]]) for k in range(n_channels) if cls[k] != n_classes[k]]
        rule = _class_rule([], [sym_class[c] for c in w[1:]] + w_tail, recs)
        by_first.setdefault(sym_class[w[0]], []).append(rule)
    cur, cur_bytes = {}, 0
    def flush():
        nonlocal cur, cur_bytes
        if cur:
            firsts = [g for g in first_glyphs if in_cd[g] in cur]
            tok_subtables.append(_class_subtable(glyph_map, firsts, {}, in_cd, cur, n_tok_classes))
        cur, cur_bytes = {}, 0
    for cls in sorted(by_first):
        for rule in by_first[cls]:
            b = _rule_bytes(rule)
            if cur_bytes + b > SUBTABLE_BUDGET:
                flush()
            cur.setdefault(cls, []).append(rule)
            cur_bytes += b
    flush()
    lookups[3] = _lookup(6, tok_subtables, extension=True)

    # L4..: recurrent heads
    flag = IGNORE_BASE if use_flags else 0
    n_rules_total = 0
    for k, ch in enumerate(chains):
        nm, S, table = ch["name"], ch["n_states"], ch["table"]
        if is_channel(ch["src"]):
            kch = int(ch["src"][1:])
            src_glyphs = w_glyphs[kch] + [w_oov[kch]]     # class index C_k is the blank (OOV) carrier
        else:
            src_glyphs = chain_state[ch["src"]]
        n_src = len(src_glyphs)
        assert all(len(row) == n_src for row in table) and len(table) == S
        p_src, p_self = pos_in_group[ch["src"]], pos_in_group[nm]
        assert p_src < p_self
        mid = p_self - p_src - 1                      # carriers between source and this head
        gap = p_src + (group - 1 - p_self)            # carriers between previous own state and source
        in_cd = {g: c + 1 for c, g in enumerate(src_glyphs)}
        in_cd[chain_blank[nm]] = n_src + 1
        bt_cd = {g: s + 1 for s, g in enumerate(chain_state[nm])}
        rule_len = None
        subtables, cur, cur_bytes = [], {}, 0
        for c in range(n_src):
            rules = [_class_rule([0] * gap + [s + 1], [0] * mid + [n_src + 1],
                                 [_record(mid + 1, set_state[nm][table[s][c]])]) for s in range(S)]
            # start of run (or first word after a trigger): no previous state in the backtrack
            rules.append(_class_rule([], [0] * mid + [n_src + 1],
                                     [_record(mid + 1, set_state[nm][table[ch["init"]][c]])]))
            b = sum(_rule_bytes(r) for r in rules) + 2
            if cur and cur_bytes + b > SUBTABLE_BUDGET:
                subtables.append(_class_subtable(glyph_map, [src_glyphs[i] for i in cur_src], bt_cd, in_cd,
                                                 cur, n_src + 2))
                cur, cur_bytes = {}, 0
            if not cur:
                cur_src = []
            cur[c + 1] = rules
            cur_src.append(c)
            cur_bytes += b
            n_rules_total += len(rules)
        if cur:
            subtables.append(_class_subtable(glyph_map, [src_glyphs[i] for i in cur_src], bt_cd, in_cd,
                                             cur, n_src + 2))
        lookups[4 + k] = _lookup(6, subtables, flag=flag, extension=True)

    # readout: trigger preceded by the final state(s) -> badge
    r_inputs = spec["readout"]["inputs"]
    r_table = spec["readout"]["table"]
    names = [ch["name"] for ch in chains]
    assert names[-len(r_inputs):] == list(r_inputs), "readout heads must be the last heads"
    r_subtables, n_readout_rules = [], 0
    if len(r_inputs) == 1:
        bt_cd = {g: r_table[s] + 1 for s, g in enumerate(chain_state[r_inputs[0]])}
        sets = {1: [_class_rule([l + 1], [], [_record(0, set_badge[l])]) for l in range(len(labels))]}
        r_subtables.append(_class_subtable(glyph_map, [TRIG], bt_cd, {TRIG: 1}, sets, 2))
        n_readout_rules = len(labels)
    else:
        assert len(r_inputs) == 2
        first, second = r_inputs                       # table[state_first][state_second]
        S1, S2 = len(chain_state[first]), len(chain_state[second])
        # states with identical rows / columns are interchangeable for the readout
        row_key = {}
        row_cls = [row_key.setdefault(tuple(r_table[i]), len(row_key)) for i in range(S1)]
        col_key = {}
        col_cls = [col_key.setdefault(tuple(r_table[i][j] for i in range(S1)), len(col_key)) for j in range(S2)]
        rep_row = {c: i for i, c in reversed(list(enumerate(row_cls)))}
        rep_col = {c: j for j, c in reversed(list(enumerate(col_cls)))}
        n_rc, n_cc = len(row_key), len(col_key)
        cells = {(rc, cc): r_table[rep_row[rc]][rep_col[cc]] for rc in range(n_rc) for cc in range(n_cc)}
        counts = [sum(1 for v in cells.values() if v == l) for l in range(len(labels))]
        fallback = max(range(len(labels)), key=lambda l: counts[l])
        # backtrack is read right to left: nearest glyph is the state of `second`, then `first`
        bt_cd = {g: col_cls[j] + 1 for j, g in enumerate(chain_state[second])}
        bt_cd.update({g: n_cc + 1 + row_cls[i] for i, g in enumerate(chain_state[first])})
        rules = [_class_rule([cc + 1, n_cc + 1 + rc], [], [_record(0, set_badge[l])])
                 for (rc, cc), l in sorted(cells.items()) if l != fallback]
        for i in range(0, len(rules), 2000):
            r_subtables.append(_class_subtable(glyph_map, [TRIG], bt_cd, {TRIG: 1}, {1: rules[i:i + 2000]}, 2))
        # any other pair of final states -> the most common label
        any_cd = {g: 1 for g in chain_state[second]}
        r_subtables.append(_class_subtable(glyph_map, [TRIG], any_cd, {TRIG: 1},
                                           {1: [_class_rule([1], [], [_record(0, set_badge[fallback])])]}, 2))
        n_readout_rules = len(rules) + 1
    lookups[4 + n_chains] = _lookup(6, r_subtables, flag=flag, extension=len(r_subtables) > 1)

    gsub = newTable("GSUB")
    gsub.table = ot.GSUB()
    gsub.table.Version = 0x00010000
    ll = ot.LookupList()
    ll.Lookup = lookups
    ll.LookupCount = len(lookups)
    gsub.table.LookupList = ll
    feat = ot.Feature()
    feat.FeatureParams = None
    feat.LookupListIndex = list(range(n_main))
    feat.LookupCount = n_main
    frec = ot.FeatureRecord()
    frec.FeatureTag = feature_tag
    frec.Feature = feat
    fl = ot.FeatureList()
    fl.FeatureRecord = [frec]
    fl.FeatureCount = 1
    gsub.table.FeatureList = fl
    sl = ot.ScriptList()
    sl.ScriptRecord = []
    for tag in ("DFLT", "latn"):
        ls = ot.DefaultLangSys()
        ls.LookupOrder = None
        ls.ReqFeatureIndex = 0xFFFF
        ls.FeatureIndex = [0]
        ls.FeatureCount = 1
        sc = ot.Script()
        sc.DefaultLangSys = ls
        sc.LangSysRecord = []
        sc.LangSysCount = 0
        sr = ot.ScriptRecord()
        sr.ScriptTag = tag
        sr.Script = sc
        sl.ScriptRecord.append(sr)
    sl.ScriptCount = len(sl.ScriptRecord)
    gsub.table.ScriptList = sl
    font["GSUB"] = gsub

    t1 = time.time()
    font.save(out_path)
    info = {
        "path": out_path, "glyphs": len(order), "lookups": len(lookups), "main_lookups": n_main,
        "vocab_words": len(vocab), "tokenizer_subtables": len(tok_subtables),
        "transition_rules": n_rules_total, "readout_rules": n_readout_rules,
        "word_channels": n_channels, "heads": [[ch["name"], ch["n_states"], ch["src"]] for ch in chains],
        "feature": feature_tag,
        "build_s": round(t1 - t0, 2), "save_s": round(time.time() - t1, 2),
    }
    if verbose:
        print(json.dumps(info), file=sys.stderr)
    return info


def main():
    ap = argparse.ArgumentParser(description="Compile a ShaperNet spec into an OpenType font")
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--family", default="ShaperNet")
    ap.add_argument("--feature", default="ccmp")
    a = ap.parse_args()
    with open(a.spec) as f:
        spec = json.load(f)
    info = compile_font(spec, a.out, family=a.family, feature_tag=a.feature, verbose=False)
    print(json.dumps(info), file=sys.stderr)


if __name__ == "__main__":
    main()
