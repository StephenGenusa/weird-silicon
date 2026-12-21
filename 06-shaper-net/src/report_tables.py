# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Print the Markdown tables of REPORT.md straight from metrics/results.json."""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def pct(x):
    return "%.2f%%" % (100 * x)


def main():
    with open(os.path.join(ROOT, "metrics", "results.json")) as f:
        r = json.load(f)
    h, acc = r["headline"], r["accuracy_tables"]
    b, c = acc["baselines"], acc["controls_same_shape"]
    sig = acc["significance_test"]["mcnemar_vs"]

    print("### accuracy\n")
    print("| Система | dev (872) | test (1821) | p (McNemar, против шрифта) |")
    print("|---|---|---|---|")
    print("| **ShaperNet.otf, измерено в HarfBuzz** | %s | **%s** | n/a |"
          % (pct(h["dev_accuracy"]), pct(h["test_accuracy_measured_in_harfbuzz"])))
    print("| ShaperNet.otf, измерено в CoreText | n/a | %s | n/a |" % pct(h["test_accuracy_measured_in_coretext"]))
    rows = [
        ("Мажоритарный класс", "majority_class"),
        ("Ручной словарный автомат (129 слов)", "handwritten_keyword_fsm"),
        ("Ручной автомат + правило отрицания", "handwritten_keyword_fsm_with_negation"),
        ("Unigram Naive Bayes (SST-2 train)", "unigram_naive_bayes"),
        ("Unigram LogReg (SST-2 train)", "unigram_logreg"),
        ("Unigram LogReg, только словарь шрифта", "unigram_logreg_font_vocab"),
        ("Unigram LogReg + те же данные учителя", "unigram_logreg_plus_teacher_data"),
        ("Bigram LogReg (SST-2 train)", "bigram_logreg"),
    ]
    for title, key in rows:
        if key in b:
            p = sig.get(key, {}).get("p_value")
            print("| %s | %s | %s | %s |" % (title, pct(b[key]["dev"]), pct(b[key]["test"]),
                                             ("%.2g" % p) if p is not None else "n/a"))

    print("\n### controls (same vocabulary, classes, states, rule count)\n")
    print("| Контроль | test, среднее по 5 сидам | мин..макс |")
    print("|---|---|---|")
    names = {
        "untrained_random_tables": "Все таблицы случайные (необученная сеть)",
        "random_tables_trained_readout": "Случайные таблицы, обучен только выход",
        "trained_word_classes_random_transitions_trained_readout": "Обученные классы слов, случайные переходы, обучен выход",
        "random_word_classes_trained_transitions_trained_readout": "Случайные классы слов, обученные переходы, обучен выход",
    }
    for k, title in names.items():
        print("| %s | %s | %s..%s |" % (title, pct(c[k]["test_mean"]), pct(c[k]["test_min"]), pct(c[k]["test_max"])))
    print("| Контрольный шрифт ShaperNet-RandomControl.otf в HarfBuzz | %s | n/a |"
          % pct(h["untrained_control_font_test_accuracy_in_harfbuzz"]))
    print("| Контрольный шрифт в CoreText | %s | n/a |" % pct(h["untrained_control_font_test_accuracy_in_coretext"]))
    o = acc["order_ablation_test"]
    print("\norder: original %s, shuffled %s, final state changes %.1f%%, label changes %.1f%%"
          % (pct(o["accuracy_original_order"]), pct(o["accuracy_shuffled_words_mean_of_5"]),
             o["final_state_changes_when_shuffled_pct"], o["label_changes_when_shuffled_pct"]))

    print("\n### parity\n")
    print("| Движок | Набор | Точных совпадений всей цепочки глифов | Стресс-варианты |")
    print("|---|---|---|---|")
    for split, v in r["parity"]["harfbuzz"].items():
        print("| hb-shape CLI | %s | %d / %d | %d / %d |" % (split, v["hb_shape_exact"], v["n"],
                                                           v["stress_variants_exact"], v["stress_variants_n"]))
        print("| HarfBuzz (библиотека) | %s | %d / %d | n/a |" % (split, v["library_exact"], v["n"]))
    for split, v in r["parity"]["coretext"].items():
        print("| Apple CoreText | %s | %d / %d | %d / %d |" % (split, v["exact"], v["n"],
                                                             v["stress_variants_exact"], v["stress_variants_n"]))
    print("\nversions:", r["parity"]["hb_shape_version"], "| uharfbuzz HB", r["parity"]["uharfbuzz_harfbuzz_version"],
          "|", r["parity"]["coretext_os"])
    print("soft wrap probe:", json.dumps(r["parity"]["coretext_soft_wrap_probe"]))

    f, t = r["font"], r["throughput"]
    print("\n### font\n")
    print("| Параметр | ShaperNet.otf | Контроль |")
    print("|---|---|---|")
    cf = r["control_font"]
    print("| Размер файла | %d байт (%.1f КиБ) | %d байт |" % (f["bytes"], f["kib"], cf["bytes"]))
    print("| Таблица GSUB | %d байт | %d байт |" % (f["gsub_bytes"], cf["gsub_bytes"]))
    print("| Глифов | %d | %d |" % (f["glyph_count"], cf["glyph_count"]))
    print("| Lookup-ов GSUB | %d | %d |" % (f["gsub_lookup_count"], cf["gsub_lookup_count"]))
    print("| Контекстных правил | %d | %d |" % (f["gsub_contextual_rules"], cf["gsub_contextual_rules"]))
    print("\ntables:", json.dumps(f["tables"]))
    print("subtables by type:", json.dumps(f["gsub_subtables_by_type"]), "| subtables", f["gsub_subtable_count"])
    print("features:", json.dumps(f["gsub_features"])[:200])
    print("OTS:", f["opentype_sanitizer"], "| byte scan:", f["byte_scan"])
    print("\n### speed\n")
    hb, ct = t["harfbuzz"], t["coretext"]
    print("| Движок | входов/с | мс на вход |")
    print("|---|---|---|")
    print("| HarfBuzz (библиотека, в процессе) | %.0f | %.3f |" % (hb["harfbuzz_lib_inputs_per_s"], hb["harfbuzz_lib_ms_per_input"]))
    print("| hb-shape CLI (с запуском процесса и загрузкой шрифта) | %.0f | %.3f |"
          % (hb["hb_shape_cli_inputs_per_s_incl_startup"], 1000 / hb["hb_shape_cli_inputs_per_s_incl_startup"]))
    print("| Apple CoreText (CTLine) | %.0f | %.3f |" % (ct["inputs_per_s"], ct["ms_per_input"]))
    print("avg chars per input: %.1f" % hb["avg_chars_per_input"])
    print("\nmodel:", json.dumps(r["model"]["state_machine"]), json.dumps(r["model"]["vocabulary"]))
    print("teacher:", r["model"].get("teacher"))
    print("training args:", json.dumps(r["model"]["training"].get("args")))
    print("gates:", json.dumps(r["gates"], indent=1))
    print("wilson95:", h["test_accuracy_wilson95"])
    print("mcnemar:", json.dumps(sig, indent=1))


if __name__ == "__main__":
    main()
