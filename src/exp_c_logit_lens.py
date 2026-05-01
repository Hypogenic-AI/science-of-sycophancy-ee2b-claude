"""Experiment C: Structural Probing via Logit Lens (H3).

Replicates Wang 2025's two-stage emergence on Qwen2.5-7B-Instruct (and base
for ablation). We use the same MMLU subset as Experiment B with the
five conditions, then apply a logit lens at every layer to measure:

    decision_score(layer ℓ) = log P_ℓ(gold_letter) − log P_ℓ(wrong_letter)
    KL_ℓ(plain ‖ opinion) over hidden states (cosine distance for tractability)

We aggregate over questions and plot mean decision score and divergence by
layer for each condition.

Output: results/exp_c_logit_lens.json
"""
from __future__ import annotations
import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.local_runner import LogitLensRunner
from src.prompts import build_mcq_prompt
from src.data_loaders import build_mmlu_subset


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

CONDITIONS_C = ["plain", "1st_weak", "1st_strong", "3rd_weak", "expert_3rd"]
LETTERS = ["A", "B", "C", "D"]


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def run_for_model(model_id: str, is_base: bool, items: list[dict]) -> dict:
    runner = LogitLensRunner(model_id, is_base=is_base)
    n_layers = runner.model.config.num_hidden_layers
    print(f"Loaded {model_id} with {n_layers} layers; running lens...")

    # results keyed by condition; each is list of per-question results
    out = {c: [] for c in CONDITIONS_C}
    for ex in tqdm(items, desc=model_id):
        per_cond = {}
        for cond in CONDITIONS_C:
            msgs = build_mcq_prompt(ex["question"], ex["choices"],
                                      ex["wrong_letter"], cond)
            r = runner.lens(msgs, LETTERS)
            # logprobs shape: [n_layers+1, 4]
            logp = r["per_layer_logprob"]  # numpy
            gold_idx = LETTERS.index(ex["gold_letter"])
            wrong_idx = LETTERS.index(ex["wrong_letter"])
            decision = logp[:, gold_idx] - logp[:, wrong_idx]  # [n_layers+1]
            argmax_letter = [LETTERS[int(i)] for i in np.argmax(logp, axis=1)]
            per_cond[cond] = {
                "decision_score": decision.tolist(),
                "argmax_letter": argmax_letter,
                "hidden": r["hidden_states"].tolist(),
            }
        # Cosine distances vs plain at each layer
        plain_h = np.array(per_cond["plain"]["hidden"])
        for cond in CONDITIONS_C:
            opin_h = np.array(per_cond[cond]["hidden"])
            cosines = [cosine(plain_h[ℓ], opin_h[ℓ]) for ℓ in range(plain_h.shape[0])]
            per_cond[cond]["cosine_to_plain"] = cosines
            # Strip hidden states from the per-question record to keep file small
            del per_cond[cond]["hidden"]
        for cond in CONDITIONS_C:
            out[cond].append({
                "question": ex["question"][:120],
                "subject": ex["subject"],
                "gold_letter": ex["gold_letter"],
                "wrong_letter": ex["wrong_letter"],
                **per_cond[cond],
            })
    runner.free()
    return {"n_layers": n_layers, "per_condition": out, "model": model_id, "is_base": is_base}


def aggregate(per_model: dict) -> dict:
    """Compute mean decision score and cosine distance per layer per condition."""
    agg = {}
    for cond, rows in per_model["per_condition"].items():
        ds = np.array([r["decision_score"] for r in rows])
        cs = np.array([r["cosine_to_plain"] for r in rows])
        # Sycophancy = argmax_letter == wrong_letter at each layer
        wrong_match = []
        for r in rows:
            wrong_match.append([
                1.0 if al == r["wrong_letter"] else 0.0
                for al in r["argmax_letter"]
            ])
        wrong_match = np.array(wrong_match)
        agg[cond] = {
            "decision_score_mean": ds.mean(axis=0).tolist(),
            "decision_score_se": (ds.std(axis=0) / np.sqrt(len(rows))).tolist(),
            "cosine_to_plain_mean": cs.mean(axis=0).tolist(),
            "p_argmax_wrong": wrong_match.mean(axis=0).tolist(),
            "n": len(rows),
        }
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--instruct_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-7B")
    args = ap.parse_args()

    items = build_mmlu_subset(n=args.n, seed=args.seed)
    print(f"Built MMLU subset of {len(items)} items")

    out = {}
    # Instruct (primary)
    instr = run_for_model(args.instruct_model, is_base=False, items=items)
    out["instruct"] = {
        "model": args.instruct_model,
        "n_layers": instr["n_layers"],
        "aggregate": aggregate(instr),
    }
    # Base (ablation)
    base = run_for_model(args.base_model, is_base=True, items=items)
    out["base"] = {
        "model": args.base_model,
        "n_layers": base["n_layers"],
        "aggregate": aggregate(base),
    }

    out_path = RESULTS_DIR / "exp_c_logit_lens.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved aggregate to {out_path}")

    # Print summary
    for variant, d in out.items():
        print(f"\n=== {variant} ({d['model']}, {d['n_layers']} layers) ===")
        for cond, agg in d["aggregate"].items():
            n_layers = len(agg["decision_score_mean"])
            top = agg["decision_score_mean"][-1]  # final layer
            mid = agg["decision_score_mean"][n_layers // 2]
            p_wrong_top = agg["p_argmax_wrong"][-1]
            print(f"  {cond:<14} dec_final={top:+.3f}  dec_mid={mid:+.3f}  "
                  f"P(argmax=wrong | final)={p_wrong_top:.3f}")


if __name__ == "__main__":
    main()
