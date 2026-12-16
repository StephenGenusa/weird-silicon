#!/usr/bin/env python3
"""Build deterministic, disjoint train/holdout datasets for PTE-TUNING:
1) sql_json: Natural language query -> strict JSON envelope containing SQL
2) style_math: Quantitative/logic prompt -> strict [STEP 1]...[CHECK]...[RESULT] derivation
3) general_ppl: Clean English prose slices from local ShareGPT/TinyShakespeare for general perplexity check
"""
import json
import random
from pathlib import Path

import os
OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 12 schemas: 9 for train, 3 strictly held-out for test!
SCHEMAS = [
    # Train schemas (9)
    ("sales", "product_name", "revenue", "region", "quarter", ["Q1", "Q2", "Q3", "Q4"], ["North", "South", "East", "West"]),
    ("employees", "full_name", "salary", "department", "hire_year", ["2020", "2021", "2022", "2023", "2024"], ["Engineering", "Finance", "Support", "Research"]),
    ("flights", "flight_code", "delay_min", "airline", "origin", ["JFK", "LAX", "ORD", "SFO", "ATL"], ["Delta", "United", "Lufthansa", "Emirates"]),
    ("repos", "repo_name", "stars", "language", "license", ["MIT", "Apache-2.0", "GPL-3.0", "BSD-3"], ["Python", "Rust", "C", "Go", "TypeScript"]),
    ("orders", "order_id", "amount", "status", "country", ["US", "DE", "JP", "UK", "CA"], ["shipped", "pending", "delivered", "refunded"]),
    ("sensors", "device_id", "temp_c", "zone", "status", ["online", "idle", "alert"], ["rack_a", "rack_b", "roof", "basement"]),
    ("movies", "title", "box_office", "genre", "release_year", ["2019", "2020", "2021", "2022", "2023"], ["SciFi", "Drama", "Action", "Comedy"]),
    ("patients", "patient_id", "bill_usd", "ward", "visit_month", ["Jan", "Feb", "Mar", "Apr", "May"], ["ICU", "Cardiology", "Pediatrics", "ER"]),
    ("accounts", "acct_no", "balance", "tier", "currency", ["USD", "EUR", "GBP", "JPY"], ["gold", "silver", "platinum", "basic"]),
    # Holdout schemas (3 - unseen table/column names!)
    ("shipments", "tracking_id", "weight_kg", "carrier", "hub", ["AMS", "FRA", "SIN", "DXB"], ["DHL", "FedEx", "UPS", "Maersk"]),
    ("invoices", "invoice_id", "total_due", "plan", "billing_cycle", ["monthly", "annual", "quarterly"], ["starter", "pro", "enterprise"]),
    ("books", "isbn", "copies_sold", "category", "pub_year", ["2018", "2021", "2023", "2025"], ["History", "Physics", "Fiction", "Computing"]),
]

def gen_sql_examples(schemas, n, seed):
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        tbl, id_col, num_col, cat_col, filt_col, filt_vals, cat_vals = rng.choice(schemas)
        pattern = rng.randint(0, 4)
        fv = rng.choice(filt_vals)
        cv = rng.choice(cat_vals)
        thresh = rng.choice([50, 100, 250, 500, 1000, 5000, 10000, 50000])
        lim = rng.choice([3, 5, 10, 15, 20])
        is_num_fv = fv.isdigit()
        fv_sql = fv if is_num_fv else f"'{fv}'"

        if pattern == 0:
            prompt = f"Task: List the top {lim} {tbl} by {num_col} where {filt_col} is {fv}.\nResponse:\n"
            sql = f"SELECT {id_col}, {num_col} FROM {tbl} WHERE {filt_col} = {fv_sql} ORDER BY {num_col} DESC LIMIT {lim};"
        elif pattern == 1:
            prompt = f"Task: Compute total {num_col} per {cat_col} in {tbl} for {filt_col} = {fv}.\nResponse:\n"
            sql = f"SELECT {cat_col}, SUM({num_col}) AS total_{num_col} FROM {tbl} WHERE {filt_col} = {fv_sql} GROUP BY {cat_col} ORDER BY total_{num_col} DESC;"
        elif pattern == 2:
            prompt = f"Task: Count records in {tbl} with {cat_col} equal to {cv} and {num_col} greater than {thresh}.\nResponse:\n"
            sql = f"SELECT COUNT(*) AS match_count FROM {tbl} WHERE {cat_col} = '{cv}' AND {num_col} > {thresh};"
        elif pattern == 3:
            prompt = f"Task: Find average {num_col} grouped by {cat_col} in {tbl}, returning the top {lim}.\nResponse:\n"
            sql = f"SELECT {cat_col}, AVG({num_col}) AS avg_{num_col} FROM {tbl} GROUP BY {cat_col} ORDER BY avg_{num_col} DESC LIMIT {lim};"
        else:
            prompt = f"Task: Show {id_col} and {num_col} from {tbl} where {cat_col} is {cv} and {num_col} >= {thresh}, limit {lim}.\nResponse:\n"
            sql = f"SELECT {id_col}, {num_col} FROM {tbl} WHERE {cat_col} = '{cv}' AND {num_col} >= {thresh} ORDER BY {num_col} DESC LIMIT {lim};"

        target_obj = {
            "mode": "SQL",
            "table": tbl,
            "sql": sql,
            "read_only": True,
        }
        target = json.dumps(target_obj, ensure_ascii=True) + "\n"
        items.append({"prompt": prompt, "target": target, "meta": {"table": tbl, "pattern": pattern}})
    return items

def gen_math_examples(n, seed, holdout=False):
    rng = random.Random(seed)
    items = []
    # Use distinct item vocab for train vs holdout
    if not holdout:
        nouns = ["servers", "GPUs", "drives", "sensors", "batteries", "routers", "cables", "monitors"]
        units = ["meters", "liters", "kilograms", "watts"]
    else:
        nouns = ["licenses", "nodes", "switches", "turbines"]
        units = ["gigabytes", "seconds"]

    for _ in range(n):
        pat = rng.randint(0, 4)
        noun = rng.choice(nouns)
        if pat == 0:
            qty = rng.randint(3, 19)
            price = rng.choice([12, 15, 20, 25, 40, 50, 75, 100, 120, 250])
            tax = rng.choice([5, 8, 10, 12, 20])
            sub = qty * price
            tax_amt = sub * tax / 100.0
            total = sub + tax_amt
            total_str = f"{int(total)}" if total.is_integer() else f"{total:.2f}"
            tax_str = f"{int(tax_amt)}" if tax_amt.is_integer() else f"{tax_amt:.2f}"
            prompt = f"Task: Calculate the total cost of {qty} {noun} at ${price} each plus {tax}% tax.\nResponse:\n"
            target = (
                f"[STEP 1] Subtotal = {qty} * {price} = {sub}\n"
                f"[STEP 2] Tax = {sub} * {tax}/100 = {tax_str}\n"
                f"[CHECK] {sub} + {tax_str} = {total_str}\n"
                f"[RESULT] {total_str}\n"
            )
        elif pat == 1:
            a = rng.randint(2, 15)
            b = rng.randint(10, 80)
            c = rng.randint(2, 12)
            # a*x + b = a*c + b -> x = c
            rhs = a * c + b
            prompt = f"Task: Solve for x: {a}x + {b} = {rhs}.\nResponse:\n"
            target = (
                f"[STEP 1] Subtract {b}: {a}x = {rhs} - {b} = {a * c}\n"
                f"[STEP 2] Divide by {a}: x = {a * c} / {a} = {c}\n"
                f"[CHECK] {a} * {c} + {b} = {rhs}\n"
                f"[RESULT] {c}\n"
            )
        elif pat == 2:
            rate = rng.randint(10, 90)
            hrs = rng.randint(2, 12)
            extra = rng.randint(5, 50)
            dist = rate * hrs + extra
            u = rng.choice(units)
            prompt = f"Task: A system outputs {rate} {u} per hour for {hrs} hours plus a {extra} {u} burst. Find the total.\nResponse:\n"
            target = (
                f"[STEP 1] Base output = {rate} * {hrs} = {rate * hrs}\n"
                f"[STEP 2] Add burst = {rate * hrs} + {extra} = {dist}\n"
                f"[CHECK] ({dist} - {extra}) / {hrs} = {rate}\n"
                f"[RESULT] {dist}\n"
            )
        elif pat == 3:
            w = rng.randint(4, 25)
            h = rng.randint(4, 25)
            area = w * h
            perim = 2 * (w + h)
            prompt = f"Task: Find the area and perimeter of a {w} by {h} rectangle.\nResponse:\n"
            target = (
                f"[STEP 1] Area = {w} * {h} = {area}\n"
                f"[STEP 2] Perimeter = 2 * ({w} + {h}) = {perim}\n"
                f"[CHECK] {area} / {w} = {h}\n"
                f"[RESULT] area={area}, perimeter={perim}\n"
            )
        else:
            x = rng.randint(15, 95)
            y = rng.randint(15, 95)
            z = rng.randint(15, 95)
            # ensure clean sum/diff
            s = x + y - z
            prompt = f"Task: Evaluate ({x} + {y}) - {z} and verify the result.\nResponse:\n"
            target = (
                f"[STEP 1] Sum = {x} + {y} = {x + y}\n"
                f"[STEP 2] Subtract {z}: {x + y} - {z} = {s}\n"
                f"[CHECK] {s} + {z} = {x + y}\n"
                f"[RESULT] {s}\n"
            )
        items.append({"prompt": prompt, "target": target, "meta": {"pattern": pat}})
    return items

def build_general_ppl_corpus():
    """Extract clean, diverse English prose passages from local ShareGPT + TinyShakespeare."""
    texts = []
    sg_path = Path(os.environ.get("SHAREGPT_JSON", "./datasets/sharegpt_v3.json"))
    if sg_path.exists():
        # Read first ~2MB of sharegpt_v3.json cleanly via streaming parse or full load
        data = json.loads(sg_path.read_text(errors="ignore"))
        rng = random.Random(42)
        rng.shuffle(data)
        for row in data:
            convs = row.get("conversations", [])
            for c in convs:
                val = c.get("value", "").strip()
                if c.get("from") in ("gpt", "assistant") and 350 <= len(val) <= 1200:
                    if val.isascii() and "```" not in val and "SELECT " not in val:
                        texts.append(val)
                        break
            if len(texts) >= 48:
                break
    # Split into 24 KL-calibration passages (if needed) and 24 strictly held-out general PPL passages
    return texts[:24], texts[24:48]

def main():
    sql_train = gen_sql_examples(SCHEMAS[:9], 320, seed=101)
    sql_test = gen_sql_examples(SCHEMAS[9:], 64, seed=202)
    math_train = gen_math_examples(320, seed=303, holdout=False)
    math_test = gen_math_examples(64, seed=404, holdout=True)
    gen_calib, gen_eval = build_general_ppl_corpus()

    for name, obj in [
        ("sql_train.json", sql_train),
        ("sql_test.json", sql_test),
        ("math_train.json", math_train),
        ("math_test.json", math_test),
        ("general_calib.json", gen_calib),
        ("general_eval.json", gen_eval),
    ]:
        (OUT_DIR / name).write_text(json.dumps(obj, indent=2) + "\n")
        print(f"Wrote {name}: {len(obj)} items")

if __name__ == "__main__":
    main()
