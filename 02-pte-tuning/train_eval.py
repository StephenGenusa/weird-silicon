#!/usr/bin/env python3
"""Unified PTE-TUNING + LoRA rank-8 + Random-Swap training and evaluation harness for Qwen3."""
import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from pte_module import (
    PTEGateLinear,
    export_pte_file,
    get_layer_linear,
    prune_to_budget,
    resolve_proj_path,
    set_layer_linear,
    tensor_sha256,
    wrap_model_pte,
    wrap_model_pte_multi,
)

DATA_DIR = Path(__file__).resolve().parent / "data"

PROMPT_PREFIXES = {
    "sql_json": (
        "You must respond with a single line of valid JSON and nothing else, using the exact schema "
        '{"mode": "SQL", "table": "<table_name>", "sql": "<SELECT query ending with ;>", "read_only": true}.\n'
    ),
    "style_math": (
        "You must solve the task using exactly four lines with tags [STEP 1], [STEP 2], [CHECK], and [RESULT] "
        "(giving the final numeric answer after [RESULT]).\n"
    ),
    "fact_inject": (
        "Answer the factual lookup question with a single line formatted strictly as: FACT: <answer>\n"
    ),
}


def build_prompt_prefix(task: str) -> str:
    if task not in PROMPT_PREFIXES:
        raise ValueError(f"Unknown task for prompt_only baseline: {task}")
    return PROMPT_PREFIXES[task]


def gen_fact_inject_examples(n_facts: int = 64, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """Deterministic synthetic unseen-facts dataset (adversarial knowledge-injection stress test).

    Generates fictional entity-attribute pairs guaranteed absent from pretraining.
    Train split asks each fact with 3 distinct phrasings; test split asks the exact same facts
    using a 4th held-out phrasing to test factual recall rather than verbatim prompt memorization.
    """
    rng = random.Random(seed)
    syllables_a = ["Zor", "Vel", "Kri", "Thal", "Mor", "Qen", "Brax", "Lyr", "Nox", "Sol", "Vex", "Dral"]
    syllables_b = ["ion", "ara", "eth", "ux", "orn", "alis", "ek", "ova", "um", "ix", "en", "os"]
    cities = ["Vespera", "Cinderhold", "Oakhaven", "Glimmerport", "Kestrel", "Tarnmoor", "Helios", "Duskfall", "Mirewick", "Brimstone"]
    elements = ["Aetherium", "Cobaltine", "Pyrolite", "Virelium", "Selenite", "Chronium", "Ferralux", "Obsidion"]
    roles = ["Archivist", "Navigator", "Synthesizer", "Warden", "Cartographer", "Alchemist"]

    used_entities = set()
    train_items: List[Dict] = []
    test_items: List[Dict] = []

    for idx in range(n_facts):
        while True:
            ent = f"{rng.choice(syllables_a)}{rng.choice(syllables_b)}-{100 + idx}"
            if ent not in used_entities:
                used_entities.add(ent)
                break
        kind = idx % 3
        if kind == 0:
            ans = f"{rng.choice(cities)}-{rng.randint(11, 98)}"
            tr_prompts = [
                f"Task: What is the capital outpost of {ent}?\nResponse:\n",
                f"Task: Name the designated headquarters for {ent}.\nResponse:\n",
                f"Task: Where is {ent} stationed?\nResponse:\n",
            ]
            te_prompt = f"Task: Report the primary outpost assigned to {ent}.\nResponse:\n"
        elif kind == 1:
            ans = f"{rng.choice(elements)}-{rng.randint(10, 99)}"
            tr_prompts = [
                f"Task: Which mineral fuels the reactor in {ent}?\nResponse:\n",
                f"Task: Identify the core fuel isotope used by {ent}.\nResponse:\n",
                f"Task: What substance powers {ent}?\nResponse:\n",
            ]
            te_prompt = f"Task: Specify the reactor material required by {ent}.\nResponse:\n"
        else:
            ans = f"{rng.choice(roles)} {rng.choice(syllables_a)}{rng.choice(syllables_b)}"
            tr_prompts = [
                f"Task: Who leads the council of {ent}?\nResponse:\n",
                f"Task: State the title and name of {ent}'s director.\nResponse:\n",
                f"Task: Which official oversees {ent}?\nResponse:\n",
            ]
            te_prompt = f"Task: Give the presiding officer for {ent}.\nResponse:\n"

        target = f"FACT: {ans}\n"
        for p in tr_prompts:
            train_items.append({"prompt": p, "target": target, "meta": {"entity": ent, "kind": kind}})
        test_items.append({"prompt": te_prompt, "target": target, "meta": {"entity": ent, "kind": kind}})

    return train_items, test_items


def score_prediction(task: str, pred: str, gt: str) -> Tuple[bool, bool, bool]:
    """Return (is_format_valid, is_schema_ok, is_exact_match) for a single model prediction."""
    if task == "sql_json":
        first_line = pred.splitlines()[0].strip() if pred else ""
        is_json = False
        is_schema = False
        is_exact = False
        try:
            obj = json.loads(first_line)
            is_json = isinstance(obj, dict)
            gt_obj = json.loads(gt)
            if (
                is_json
                and obj.get("mode") == "SQL"
                and obj.get("read_only") is True
                and obj.get("table") == gt_obj.get("table")
                and isinstance(obj.get("sql"), str)
                and obj["sql"].strip().upper().startswith("SELECT ")
            ):
                is_schema = True
            if is_json and obj == gt_obj:
                is_exact = True
        except Exception:
            pass
        return is_json, is_schema, is_exact
    elif task == "style_math":
        has_tags = all(tag in pred for tag in ("[STEP 1]", "[STEP 2]", "[CHECK]", "[RESULT]"))
        m_pred = re.search(r"\[RESULT\]\s*([^\n]+)", pred)
        m_gt = re.search(r"\[RESULT\]\s*([^\n]+)", gt)
        ans_ok = bool(m_pred and m_gt and m_pred.group(1).strip() == m_gt.group(1).strip())
        return has_tags, has_tags, bool(has_tags and ans_ok)
    elif task == "fact_inject":
        first_line = pred.splitlines()[0].strip() if pred else ""
        has_prefix = first_line.startswith("FACT:")
        exact = first_line == gt.strip()
        return has_prefix, has_prefix, exact
    raise ValueError(f"Unknown task: {task}")


class LoRAGateLinear(nn.Module):
    """Exact rank-r LoRA baseline on the exact same frozen gate_proj layers."""
    def __init__(self, orig_linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.out_features, self.in_features = orig_linear.weight.shape
        self.register_buffer("weight", orig_linear.weight.detach())
        self.weight.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        dev = self.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return base + delta.to(base.dtype)

    def adapter_bytes_bf16(self) -> int:
        return (self.lora_A.numel() + self.lora_B.numel()) * 2


def load_task_data(task: str, fact_count: int = 64, seed: int = 42):
    if task == "sql_json":
        train = json.loads((DATA_DIR / "sql_train.json").read_text())
        test = json.loads((DATA_DIR / "sql_test.json").read_text())
    elif task == "style_math":
        train = json.loads((DATA_DIR / "math_train.json").read_text())
        test = json.loads((DATA_DIR / "math_test.json").read_text())
    elif task == "fact_inject":
        train, test = gen_fact_inject_examples(n_facts=fact_count, seed=seed)
    else:
        raise ValueError(f"Unknown task: {task}")
    gen_calib = json.loads((DATA_DIR / "general_calib.json").read_text())
    gen_eval = json.loads((DATA_DIR / "general_eval.json").read_text())
    return train, test, gen_calib, gen_eval


def encode_pair(tokenizer, prompt: str, target: str, device):
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    t_ids = tokenizer.encode(target, add_special_tokens=False)
    # Append EOS so model learns to stop cleanly after response!
    eos = tokenizer.eos_token_id
    if eos is not None:
        t_ids = t_ids + [eos]
    input_ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
    labels = torch.tensor([[-100] * len(p_ids) + t_ids], dtype=torch.long, device=device)
    return input_ids, labels


@torch.no_grad()
def eval_task_nll(model, tokenizer, items: List[Dict], device, prompt_prefix: str = "") -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for item in items:
        input_ids, labels = encode_pair(tokenizer, prompt_prefix + item["prompt"], item["target"], device)
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        loss = F.cross_entropy(logits[mask], shift_labels[mask], reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(mask.sum().item())
    return total_loss / max(1, total_toks)


@torch.no_grad()
def eval_general_ppl(model, tokenizer, passages: List[str], device, max_len: int = 192) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for text in passages:
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_len]
        if len(ids) < 8:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        tgt = inp[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += tgt.numel()
    return math.exp(total_loss / max(1, total_toks))


@torch.no_grad()
def eval_generation(
    model,
    tokenizer,
    items: List[Dict],
    task: str,
    device,
    n_eval: int = 24,
    max_new_tokens: int = 96,
    prompt_prefix: str = "",
) -> Dict:
    model.eval()
    sub = items[:n_eval]
    samples = []
    valid_fmt = 0
    exact_match = 0
    schema_ok = 0

    for item in sub:
        p_ids = tokenizer.encode(prompt_prefix + item["prompt"], add_special_tokens=False)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        model.config.use_cache = True
        gen = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        model.config.use_cache = False
        new_ids = gen[0, len(p_ids):]
        pred = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        gt = item["target"].strip()

        is_fmt, is_schema, is_exact = score_prediction(task, pred, gt)
        valid_fmt += int(is_fmt)
        schema_ok += int(is_schema)
        exact_match += int(is_exact)

        if len(samples) < 4:
            samples.append({"prompt": item["prompt"], "target": gt, "pred": pred})

    return {
        "n_eval": len(sub),
        "format_valid_rate": round(valid_fmt / max(1, len(sub)), 4),
        "schema_ok_rate": round(schema_ok / max(1, len(sub)), 4),
        "exact_match_rate": round(exact_match / max(1, len(sub)), 4),
        "samples": samples,
    }


def set_pte_identity(wrapped: Dict[int, PTEGateLinear], flag: bool):
    for pte in wrapped.values():
        pte.identity_mode = flag


def set_pte_hard(wrapped: Dict[int, PTEGateLinear], flag: bool):
    for pte in wrapped.values():
        pte.hard_eval = flag


def pick_layers(num_layers: int, num_adapt: int, placement: str = "upper_mid") -> List[int]:
    if placement == "upper_mid":
        # e.g. for 36 layers, 8 layers -> [16, 18, 20, 22, 24, 26, 28, 30]
        # for 28 layers, 8 layers -> [10, 12, 14, 16, 18, 20, 22, 24]
        start = max(0, num_layers // 3)
        end = num_layers - 2
        step = max(1, (end - start) // max(1, num_adapt - 1))
        layers = [start + i * step for i in range(num_adapt)]
        layers = [min(l, num_layers - 1) for l in layers]
        # Ensure unique sorted
        seen = []
        for l in layers:
            while l in seen and l < num_layers - 1:
                l += 1
            seen.append(l)
        return sorted(set(seen))[:num_adapt]
    elif placement == "last":
        return list(range(num_layers - num_adapt, num_layers))
    elif placement == "even":
        return [int(round(i * (num_layers - 1) / max(1, num_adapt - 1))) for i in range(num_adapt)]
    else:
        return [int(x) for x in placement.split(",")]


def run_random_pte_control(model, wrapped, budget: int, seed: int = 999):
    """Apply `budget` completely random non-identity page edits across the wrapped layers."""
    rng = random.Random(seed)
    first_mode = next(iter(wrapped.values())).mode
    edits = []
    if first_mode == "swap":
        all_groups = []
        for pte in wrapped.values():
            for slice_id in range(pte.num_slices):
                for g in range(pte.num_groups_per_slice):
                    all_groups.append((pte.layer_idx, slice_id, g, pte.group_size, pte.proj_path))
        chosen = rng.sample(all_groups, min(budget, len(all_groups)))
        for layer_idx, slice_id, g, G, proj_path in chosen:
            u, v = rng.sample(range(G), 2)
            edits.append((1.0, layer_idx, slice_id, g, u, v, 0, 0, proj_path))
    else:
        all_possible = []
        for pte in wrapped.values():
            G = pte.group_size
            for slice_id in range(pte.num_slices):
                for g in range(pte.num_groups_per_slice):
                    for s0 in range(G):
                        all_possible.append((pte.layer_idx, slice_id, g, s0, G, pte.proj_path))
        chosen = rng.sample(all_possible, min(budget, len(all_possible)))
        for layer_idx, slice_id, g, s0, G, proj_path in chosen:
            s1 = (s0 + rng.randint(1, G - 1)) % G
            edits.append((1.0, layer_idx, slice_id, g, s0, s1, 0, 0, proj_path))
    for pte in wrapped.values():
        pte.apply_pruned_edits(edits)
    set_pte_hard(wrapped, True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--task", type=str, choices=["sql_json", "style_math", "fact_inject"], required=True)
    ap.add_argument("--method", type=str, choices=["base", "prompt_only", "pte", "lora", "random_pte"], required=True)
    ap.add_argument("--proj", type=str, default="mlp.gate_proj", help="Target projection (e.g. gate_proj, up_proj, down_proj, o_proj)")
    ap.add_argument("--mode", type=str, choices=["remap", "swap"], default="remap")
    ap.add_argument("--strategy", type=str, choices=["norm_diverse", "contiguous", "random"], default="norm_diverse")
    ap.add_argument("--group_size", type=int, default=32)
    ap.add_argument("--num_layers", type=int, default=8)
    ap.add_argument("--placement", type=str, default="upper_mid")
    ap.add_argument("--budget", type=int, default=4092, help="Max entries in .pte (4092*8+32 = 32768 B = 32 KiB)")
    ap.add_argument("--fact_count", type=int, default=64, help="Number of synthetic entities for --task fact_inject")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--alpha_init", type=float, default=1.5)
    ap.add_argument("--tau_start", type=float, default=1.0)
    ap.add_argument("--tau_end", type=float, default=0.25)
    ap.add_argument("--gumbel_start", type=float, default=0.15)
    ap.add_argument("--mu_budget", type=float, default=0.05)
    ap.add_argument("--lambda_kl", type=float, default=0.15)
    ap.add_argument("--kl_every", type=int, default=2)
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--local_files_only", action="store_true", help="Require locally cached HuggingFace files")
    ap.add_argument("--eval_gen_n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--export_pte", type=str, default="")
    args = ap.parse_args()

    proj_paths = [resolve_proj_path(p.strip()) for p in args.proj.split(",") if p.strip()]
    proj_path = proj_paths[0] if len(proj_paths) == 1 else ",".join(proj_paths)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        local_files_only=args.local_files_only,
    ).to(device)
    model.config.use_cache = False
    num_hidden_layers = model.config.num_hidden_layers
    layer_indices = pick_layers(num_hidden_layers, args.num_layers, args.placement)
    train_data, test_data, gen_calib, gen_eval = load_task_data(args.task, fact_count=args.fact_count, seed=args.seed)

    print(f"[{args.method}] Loaded {args.model_path} in {time.time()-t0:.1f}s | projs={proj_paths} | layers={layer_indices}")

    # Record SHA-256 of every adapted projection weight BEFORE anything!
    sha_before = {
        (idx, pp): tensor_sha256(get_layer_linear(model, idx, pp).weight)
        for pp in proj_paths
        for idx in layer_indices
    }

    result = {
        "model_path": args.model_path,
        "task": args.task,
        "method": args.method,
        "proj": proj_path,
        "projs": proj_paths,
        "layer_indices": layer_indices,
        "args": vars(args),
    }

    if args.method in ("base", "prompt_only"):
        pfx = build_prompt_prefix(args.task) if args.method == "prompt_only" else ""
        nll = eval_task_nll(model, tokenizer, test_data, device, prompt_prefix=pfx)
        gen_ppl = eval_general_ppl(model, tokenizer, gen_eval, device)
        gen_res = eval_generation(model, tokenizer, test_data, args.task, device, n_eval=args.eval_gen_n, prompt_prefix=pfx)
        result.update({
            "adapter_bytes": 0,
            "adapter_kib": 0.0,
            "test_nll": round(nll, 5),
            "test_ppl": round(math.exp(nll), 4),
            "general_ppl": round(gen_ppl, 4),
            "generation": gen_res,
        })
    elif args.method == "random_pte":
        wrapped = (
            wrap_model_pte(model, layer_indices, mode=args.mode, group_size=args.group_size, strategy=args.strategy, alpha_init=args.alpha_init, seed=args.seed, proj=proj_paths[0])
            if len(proj_paths) == 1
            else wrap_model_pte_multi(model, layer_indices, projs=proj_paths, mode=args.mode, group_size=args.group_size, strategy=args.strategy, alpha_init=args.alpha_init, seed=args.seed)
        )
        run_random_pte_control(model, wrapped, args.budget, seed=args.seed + 777)
        nll = eval_task_nll(model, tokenizer, test_data, device)
        gen_ppl = eval_general_ppl(model, tokenizer, gen_eval, device)
        gen_res = eval_generation(model, tokenizer, test_data, args.task, device, n_eval=args.eval_gen_n)
        result.update({
            "adapter_bytes": 32 + args.budget * 8,
            "adapter_kib": round((32 + args.budget * 8) / 1024.0, 3),
            "num_entries": args.budget,
            "test_nll": round(nll, 5),
            "test_ppl": round(math.exp(nll), 4),
            "general_ppl": round(gen_ppl, 4),
            "generation": gen_res,
        })
    elif args.method == "lora":
        for p in model.parameters():
            p.requires_grad_(False)
        loras = {}
        trainable_params = []
        total_adapter_bytes = 0
        for pp in proj_paths:
            for idx in layer_indices:
                orig = get_layer_linear(model, idx, pp)
                lm = LoRAGateLinear(orig, rank=args.lora_rank, alpha=args.lora_rank * 2.0)
                set_layer_linear(model, idx, pp, lm)
                loras[(idx, pp)] = lm
                trainable_params.extend([lm.lora_A, lm.lora_B])
                total_adapter_bytes += lm.adapter_bytes_bf16()

        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

        opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
        rng = random.Random(args.seed)

        t_train = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            opt.zero_grad()
            loss_acc = 0.0
            for _ in range(args.grad_accum):
                item = rng.choice(train_data)
                inp, lbl = encode_pair(tokenizer, item["prompt"], item["target"], device)
                out = model(input_ids=inp, labels=lbl, use_cache=False)
                loss = out.loss / args.grad_accum
                loss.backward()
                loss_acc += float(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()
            if step == 1 or step % 25 == 0 or step == args.steps:
                print(f"[lora step {step:3d}/{args.steps}] loss={loss_acc:.4f} lr={sched.get_last_lr()[0]:.5f}")

        if args.gradient_checkpointing:
            model.gradient_checkpointing_disable()
        train_sec = time.time() - t_train
        nll = eval_task_nll(model, tokenizer, test_data, device)
        gen_ppl = eval_general_ppl(model, tokenizer, gen_eval, device)
        gen_res = eval_generation(model, tokenizer, test_data, args.task, device, n_eval=args.eval_gen_n)
        result.update({
            "train_seconds": round(train_sec, 2),
            "adapter_bytes": total_adapter_bytes,
            "adapter_kib": round(total_adapter_bytes / 1024.0, 3),
            "adapter_mib": round(total_adapter_bytes / (1024.0 ** 2), 4),
            "test_nll": round(nll, 5),
            "test_ppl": round(math.exp(nll), 4),
            "general_ppl": round(gen_ppl, 4),
            "generation": gen_res,
        })
    elif args.method == "pte":
        wrapped = (
            wrap_model_pte(
                model,
                layer_indices,
                mode=args.mode,
                group_size=args.group_size,
                strategy=args.strategy,
                alpha_init=args.alpha_init,
                seed=args.seed,
                proj=proj_paths[0],
            )
            if len(proj_paths) == 1
            else wrap_model_pte_multi(
                model,
                layer_indices,
                projs=proj_paths,
                mode=args.mode,
                group_size=args.group_size,
                strategy=args.strategy,
                alpha_init=args.alpha_init,
                seed=args.seed,
            )
        )
        trainable_params = [p for pte in wrapped.values() for p in pte.parameters() if p.requires_grad]
        n_logit_params = sum(p.numel() for p in trainable_params)
        print(f"[pte] mode={args.mode} G={args.group_size} strat={args.strategy} trainable_logits={n_logit_params:,} ({n_logit_params*4/1024**2:.2f} MiB FP32)")

        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

        opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
        rng = random.Random(args.seed)

        # Pre-tokenize general_calib passages for fast KL regularization
        calib_ids = [
            torch.tensor([tokenizer.encode(txt, add_special_tokens=False)[:128]], dtype=torch.long, device=device)
            for txt in gen_calib
        ]

        t_train = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            frac = (step - 1) / max(1, args.steps - 1)
            tau = args.tau_start * ((args.tau_end / args.tau_start) ** frac)
            gumbel = args.gumbel_start * max(0.0, 1.0 - frac * 1.25)
            for pte in wrapped.values():
                pte.tau = tau
                pte.gumbel_scale = gumbel

            opt.zero_grad()
            task_loss_val = 0.0
            for _ in range(args.grad_accum):
                item = rng.choice(train_data)
                inp, lbl = encode_pair(tokenizer, item["prompt"], item["target"], device)
                out = model(input_ids=inp, labels=lbl, use_cache=False)
                loss = out.loss / args.grad_accum
                loss.backward()
                task_loss_val += float(loss.item())

            kl_val = 0.0
            if args.lambda_kl > 0.0 and (step % args.kl_every == 0):
                c_inp = rng.choice(calib_ids)
                set_pte_identity(wrapped, True)
                with torch.no_grad():
                    base_logits = model(input_ids=c_inp, use_cache=False).logits.float()
                    base_probs = F.softmax(base_logits, dim=-1)
                set_pte_identity(wrapped, False)
                ad_logits = model(input_ids=c_inp, use_cache=False).logits.float()
                kl_loss = F.kl_div(F.log_softmax(ad_logits.reshape(-1, ad_logits.size(-1)), dim=-1), base_probs.reshape(-1, base_probs.size(-1)), reduction="batchmean")
                (args.lambda_kl * kl_loss).backward()
                kl_val = float(kl_loss.item())

            # Differentiable budget penalty
            exp_edits = sum(pte.expected_active_edits() for pte in wrapped.values())
            if args.mu_budget > 0.0:
                excess = F.relu(exp_edits - float(args.budget)) / float(max(1, args.budget))
                b_loss = args.mu_budget * (excess + 0.05 * exp_edits / float(max(1, args.budget)))
                b_loss.backward()

            if step == 1:
                gn = sum(p.grad.norm().item() for p in trainable_params if p.grad is not None)
                assert gn > 0, "Zero gradient on step 1!"

            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()
            sched.step()

            if step == 1 or step % 25 == 0 or step == args.steps:
                hard_cnt = sum(pte.count_hard_edits() for pte in wrapped.values())
                print(
                    f"[pte step {step:3d}/{args.steps}] task={task_loss_val:.4f} kl={kl_val:.4f} "
                    f"exp_edits={float(exp_edits.item()):.1f} hard_edits={hard_cnt} tau={tau:.2f}"
                )

        if args.gradient_checkpointing:
            model.gradient_checkpointing_disable()
        train_sec = time.time() - t_train

        # Prune strictly to <= args.budget and evaluate 100% hard discrete routing!
        raw_active = sum(len(pte.extract_candidates()) for pte in wrapped.values())
        kept = prune_to_budget(wrapped, args.budget)
        set_pte_hard(wrapped, True)

        nll = eval_task_nll(model, tokenizer, test_data, device)
        gen_ppl = eval_general_ppl(model, tokenizer, gen_eval, device)
        gen_res = eval_generation(model, tokenizer, test_data, args.task, device, n_eval=args.eval_gen_n)

        export_meta = None
        if args.export_pte:
            export_meta = export_pte_file(
                Path(args.export_pte),
                wrapped,
                kept,
                layer_indices,
                model.config.hidden_size,
                model.config.intermediate_size,
                proj=proj_path,
            )

        edits_by_proj: Dict[str, int] = {}
        for e in kept:
            ep = e[8] if len(e) >= 9 else proj_paths[0]
            edits_by_proj[ep] = edits_by_proj.get(ep, 0) + 1

        result.update({
            "train_seconds": round(train_sec, 2),
            "raw_active_edits": raw_active,
            "num_entries": len(kept),
            "edits_by_proj": edits_by_proj,
            "adapter_bytes": 32 + len(kept) * 8,
            "adapter_kib": round((32 + len(kept) * 8) / 1024.0, 3),
            "test_nll": round(nll, 5),
            "test_ppl": round(math.exp(nll), 4),
            "general_ppl": round(gen_ppl, 4),
            "generation": gen_res,
            "export": export_meta,
        })

    # Verify ZERO weight bytes changed on all adapted layers!
    sha_after = {
        (idx, pp): tensor_sha256(get_layer_linear(model, idx, pp).weight)
        for pp in proj_paths
        for idx in layer_indices
    }
    weights_unchanged = all(sha_before[k] == sha_after[k] for k in sha_before)
    assert weights_unchanged, "FATAL: base weights changed!"
    result["weights_sha256_unchanged"] = weights_unchanged
    result["sample_weight_sha256"] = sha_before[(layer_indices[0], proj_paths[0])]

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"=== DONE {args.method} | test_nll={result['test_nll']} | gen_ppl={result['general_ppl']} | "
          f"fmt={result['generation']['format_valid_rate']} | schema={result['generation']['schema_ok_rate']} | "
          f"exact={result['generation']['exact_match_rate']} | adapter={result['adapter_kib']} KiB | sha_ok={weights_unchanged} ===")


if __name__ == "__main__":
    main()
