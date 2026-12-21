# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Structural audit of the compiled font and the demo page.

Checks that the file is a plain OpenType font (only standard tables, no SVG / Wasm /
executable payload), re-parses it with fontTools, runs the OpenType Sanitizer used by
browsers (if the `ots` Python package is installed), and reports sizes and counts.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys
import tempfile

from fontTools.ttLib import TTFont

STANDARD_TABLES = {"CFF ", "COLR", "CPAL", "GDEF", "GSUB", "OS/2", "cmap", "head", "hhea", "hmtx",
                   "maxp", "name", "post"}
FORBIDDEN_TABLES = {"SVG ", "Wasm", "JSTF", "fpgm", "prep", "cvt ", "glyf", "meta", "DSIG", "morx", "mort"}
LOOKUP_TYPES = {1: "Single", 2: "Multiple", 3: "Alternate", 4: "Ligature", 5: "Context",
                6: "ChainContext", 7: "Extension", 8: "ReverseChainSingle"}


def audit_font(path):
    raw = open(path, "rb").read()
    font = TTFont(path, lazy=False)
    tables = sorted(font.reader.tables.keys())
    sizes = {t: font.reader.tables[t].length for t in tables}
    gsub = font["GSUB"].table
    lookups = gsub.LookupList.Lookup
    kinds, subtables, rules, flags = collections.Counter(), 0, 0, collections.Counter()
    for lk in lookups:
        flags[lk.LookupFlag] += 1
        for st in lk.SubTable:
            subtables += 1
            t = lk.LookupType
            if t == 7:
                t = st.ExtensionLookupType
                st = st.ExtSubTable
            kinds[LOOKUP_TYPES[t]] += 1
            if t == 6 and st.Format == 2:
                for s in st.ChainSubClassSet:
                    if s is not None:
                        rules += len(s.ChainSubClassRule)
            elif t == 6 and st.Format == 3:
                rules += 1
    feats = [(fr.FeatureTag, list(fr.Feature.LookupListIndex)) for fr in gsub.FeatureList.FeatureRecord]
    res = {
        "file": os.path.basename(path), "bytes": len(raw), "kib": round(len(raw) / 1024, 1),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "sfnt_version": raw[:4].decode("latin-1"),
        "tables": sizes, "gsub_bytes": sizes["GSUB"],
        "glyph_count": font["maxp"].numGlyphs,
        "cmap_code_points": len(font.getBestCmap()),
        "gsub_lookup_count": len(lookups), "gsub_subtable_count": subtables,
        "gsub_subtables_by_type": dict(kinds), "gsub_contextual_rules": rules,
        "gsub_lookup_flags": {str(k): v for k, v in flags.items()},
        "gsub_features": [{"tag": t, "lookups": l} for t, l in feats],
        "gsub_scripts": [sr.ScriptTag for sr in gsub.ScriptList.ScriptRecord],
        "only_standard_tables": set(tables) <= STANDARD_TABLES,
        "forbidden_tables_present": sorted(set(tables) & FORBIDDEN_TABLES),
        "has_svg_table": "SVG " in tables, "has_wasm_table": "Wasm" in tables,
        "reverse_chain_lookups": kinds.get("ReverseChainSingle", 0),
    }
    # byte-level scan for script-like payloads
    low = raw.lower()
    res["byte_scan"] = {k: (k.encode() in low) for k in ("<script", "javascript", "\x00asm", "<svg", "eval(")}
    try:
        import ots
        with tempfile.TemporaryDirectory() as d:
            r = ots.sanitize(path, os.path.join(d, "out.otf"), capture_output=True)
            msg = (r.stdout + r.stderr).decode("utf-8", "replace").strip()
            res["opentype_sanitizer"] = {"passed": r.returncode == 0, "message": msg[-300:],
                                         "version": getattr(ots, "__version__", "")}
    except ImportError:
        res["opentype_sanitizer"] = {"passed": None, "message": "ots package not installed"}
    res["structurally_clean"] = bool(
        res["only_standard_tables"] and not res["forbidden_tables_present"]
        and not any(res["byte_scan"].values()) and res["opentype_sanitizer"]["passed"] is not False)
    return res


def audit_html(path):
    text = open(path, encoding="utf-8").read()
    res = {
        "file": os.path.relpath(path), "bytes": len(text.encode("utf-8")),
        "script_tags": len(re.findall(r"<script", text, flags=re.I)),
        "inline_event_handlers": len(re.findall(r"\son[a-z]+\s*=", text, flags=re.I)),
        "javascript_urls": len(re.findall(r"javascript:", text, flags=re.I)),
        "external_resources": re.findall(r"(?:src|href)\s*=\s*[\"']?(https?:[^\"' >]+)", text, flags=re.I),
        "wasm_mentions_in_markup": len(re.findall(r"\.wasm|WebAssembly\.", text)),
        "embedded_objects": len(re.findall(r"<(?:iframe|object|embed|link)\b", text, flags=re.I)),
    }
    res["javascript_bytes"] = 0 if (res["script_tags"] == 0 and res["inline_event_handlers"] == 0
                                    and res["javascript_urls"] == 0) else None
    res["zero_js"] = res["javascript_bytes"] == 0 and not res["external_resources"] and res["embedded_objects"] == 0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True, nargs="+")
    ap.add_argument("--html", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {"fonts": [audit_font(p) for p in a.font]}
    if a.html:
        res["html"] = audit_html(a.html)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    ok = all(f["structurally_clean"] for f in res["fonts"]) and (not a.html or res["html"]["zero_js"])
    for f in res["fonts"]:
        print("%s: %d bytes, %d glyphs, %d lookups, GSUB %d bytes, %d contextual rules, tables %s, OTS %s"
              % (f["file"], f["bytes"], f["glyph_count"], f["gsub_lookup_count"], f["gsub_bytes"],
                 f["gsub_contextual_rules"], " ".join(sorted(f["tables"])), f["opentype_sanitizer"]["passed"]))
    if a.html:
        print("html: script tags %d, event handlers %d, zero JS %s"
              % (res["html"]["script_tags"], res["html"]["inline_event_handlers"], res["html"]["zero_js"]))
    print("AUDIT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
