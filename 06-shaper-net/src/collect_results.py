# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Merge all measurements into metrics/results.json and apply the go / no-go gates."""
import json
import os
import platform
import subprocess

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
M = os.path.join(ROOT, "metrics")


def load(name, default=None):
    p = os.path.join(M, name)
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f)


def main():
    ev = load("eval.json")
    hb = load("harfbuzz.json")
    hbc = load("harfbuzz_control.json")
    ct = load("coretext.json")
    ctc = load("coretext_control.json")
    audit = load("font_audit.json")
    comp, compc = load("compile.json"), load("compile_control.json")
    snap = (load("snapshot_check.json", {"snapshots": []})["snapshots"]
            + load("snapshot_check_textkit.json", {"snapshots": []})["snapshots"])
    with open(os.path.join(ROOT, "dist", "ShaperNet.spec.json")) as f:
        meta = json.load(f).get("meta", {})
    fonts = {f["file"]: f for f in audit["fonts"]}
    main_font, ctrl_font = fonts["ShaperNet.otf"], fonts["ShaperNet-RandomControl.otf"]

    test_acc = hb["splits"]["test"]["hb_shape_cli"]["accuracy_from_shaper"]
    base = ev["baselines"]
    trivial = {k: base[k]["test"] for k in ("majority_class", "handwritten_keyword_fsm",
                                            "handwritten_keyword_fsm_with_negation", "unigram_naive_bayes",
                                            "unigram_logreg")}
    hb_t, ct_t = hb["splits"]["test"], ct["splits"]["test"]
    ctrl_acc = hbc["splits"]["test"]["hb_shape_cli"]["accuracy_from_shaper"]

    gates = {
        "G1_heldout_accuracy_at_least_0.75": test_acc >= 0.75,
        "G1b_heldout_accuracy_at_least_0.80": test_acc >= 0.80,
        "G2_beats_every_trivial_baseline_on_test": all(test_acc > v for v in trivial.values()),
        "G3_harfbuzz_exact_on_entire_test_set": (
            hb_t["hb_shape_cli"]["exact_glyph_sequence_match"] == hb_t["n"]
            and hb_t["harfbuzz_lib"]["exact_glyph_sequence_match"] == hb_t["n"] and hb["all_exact"]),
        "G4_coretext_exact_on_entire_test_set": ct_t["exact_glyph_sequence_match"] == ct_t["n"] and ct["all_exact"],
        "G5_valid_opentype_under_5MB": bool(main_font["structurally_clean"] and main_font["bytes"] < 5 * 1024 * 1024
                                            and main_font["opentype_sanitizer"]["passed"]),
        "G6_zero_js_wasm_svg": bool(audit["html"]["zero_js"] and not main_font["has_svg_table"]
                                    and not main_font["has_wasm_table"] and not any(main_font["byte_scan"].values())),
        "G7_untrained_control_font_at_chance": abs(ctrl_acc - 0.5) < 0.06,
        "G9_browser_and_textview_renders_show_reference_badges": (
            len(snap) >= 4 and all(x["sequence_matches_reference"] for x in snap)),
        # tokenizer + transition rules are identical by construction; the number of readout rules
        # depends on how many distinct rows / columns the readout table happens to have
        "G8_control_font_same_shape": (
            ctrl_font["glyph_count"] == main_font["glyph_count"]
            and ctrl_font["gsub_lookup_count"] == main_font["gsub_lookup_count"]
            and comp["transition_rules"] == compc["transition_rules"]
            and (ctrl_font["gsub_contextual_rules"] - compc["readout_rules"]
                 == main_font["gsub_contextual_rules"] - comp["readout_rules"])),
    }
    verdict = "PASS" if all(gates.values()) else "NO-GO"

    res = {
        "project": "SHAPER-NET (weird-silicon #10)",
        "verdict": verdict,
        "gates": gates,
        "headline": {
            "task": "binary sentiment of unseen sentences (SST-2), verdict drawn by the font after '=>'",
            "heldout_test_sentences": hb_t["n"],
            "test_accuracy_measured_in_harfbuzz": test_acc,
            "test_accuracy_measured_in_coretext": ct_t["accuracy_from_coretext"],
            "test_accuracy_reference_python": hb_t["reference_accuracy"],
            "test_accuracy_wilson95": ev["test_confidence"]["accuracy_wilson95"],
            "dev_accuracy": hb["splits"]["dev"]["hb_shape_cli"]["accuracy_from_shaper"],
            "trivial_baselines_test": trivial,
            "stronger_references_test": {k: base[k]["test"] for k in base
                                         if k in ("bigram_logreg", "unigram_logreg_font_vocab",
                                                  "unigram_logreg_plus_teacher_data")},
            "untrained_control_font_test_accuracy_in_harfbuzz": ctrl_acc,
            "untrained_control_font_test_accuracy_in_coretext": ctc["splits"]["test"]["accuracy_from_coretext"],
        },
        "parity": {
            "harfbuzz": {k: {"n": v["n"], "hb_shape_exact": v["hb_shape_cli"]["exact_glyph_sequence_match"],
                             "library_exact": v["harfbuzz_lib"]["exact_glyph_sequence_match"],
                             "stress_variants_exact": v["stress_variants"]["exact_glyph_sequence_match"],
                             "stress_variants_n": v["stress_variants"]["n"]} for k, v in hb["splits"].items()},
            "coretext": {k: {"n": v["n"], "exact": v["exact_glyph_sequence_match"],
                             "stress_variants_exact": v["stress_variants"]["exact_glyph_sequence_match"],
                             "stress_variants_n": v["stress_variants"]["n"],
                             "fonts_used_by_runs": v["fonts_used_by_runs"]} for k, v in ct["splits"].items()},
            "hb_shape_version": hb["hb_shape_version"],
            "uharfbuzz_harfbuzz_version": hb["uharfbuzz_harfbuzz_version"],
            "coretext_os": ct_t["os"],
            "coretext_soft_wrap_probe": ct_t.get("soft_wrap_probe"),
        },
        "throughput": {
            "harfbuzz": hb_t["throughput"],
            "coretext": ct_t["throughput"],
            "note": "single thread, font already loaded, input = sentence + ' =>'",
        },
        "font": {k: main_font[k] for k in (
            "file", "bytes", "kib", "sha256", "sfnt_version", "tables", "gsub_bytes", "glyph_count",
            "gsub_lookup_count", "gsub_subtable_count", "gsub_subtables_by_type", "gsub_contextual_rules",
            "gsub_lookup_flags", "gsub_features", "only_standard_tables", "opentype_sanitizer", "byte_scan")},
        "control_font": {k: ctrl_font[k] for k in ("file", "bytes", "gsub_bytes", "glyph_count",
                                                   "gsub_lookup_count", "gsub_contextual_rules", "sha256")},
        "compiler_report": {"trained": comp, "control": compc},
        "demo_page": audit["html"],
        "model": {"training": meta, "vocabulary": ev["vocabulary"], "state_machine": ev["state_machine"],
                  "teacher": ev.get("teacher")},
        "accuracy_tables": {
            "shapernet_reference": ev["shapernet_trained"],
            "baselines": base,
            "controls_same_shape": ev["controls_same_shape"],
            "order_ablation_test": ev["order_ablation_test"],
            "significance_test": ev["test_confidence"],
        },
        "data": ev["data"],
        "environment": {
            "machine": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                      text=True).stdout.strip(),
            "macos": platform.mac_ver()[0], "python": platform.python_version(),
        },
    }
    for key, name in (("float_gru_reference_not_compilable", "float_reference.json"),
                      ("model_selection_dev_only", "model_selection.json")):
        extra = load(name)
        if extra is not None:
            res[key] = extra
    lm = os.path.join(ROOT, "metrics", "lm_feasibility.json")
    if os.path.exists(lm):
        with open(lm) as f:
            res["option_b_autocomplete_feasibility"] = json.load(f)
    snaps = os.path.join(M, "snapshots.jsonl")
    if os.path.exists(snaps):
        with open(snaps) as f:
            res["browser_snapshots"] = [json.loads(l) for l in f if l.strip().startswith("{")]
    res["rendered_badges_read_back_from_png"] = snap
    with open(os.path.join(M, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("VERDICT:", verdict)
    for k, v in gates.items():
        print("  %-45s %s" % (k, "ok" if v else "FAILED"))
    print("  test accuracy in HarfBuzz %.4f | CoreText %.4f | control font %.4f"
          % (test_acc, ct_t["accuracy_from_coretext"], ctrl_acc))


if __name__ == "__main__":
    main()
