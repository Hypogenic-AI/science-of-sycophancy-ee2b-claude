"""Build a final cross-experiment summary table for the report."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

R = Path("results")


def main():
    # Compile a simple model-level table for the README/REPORT.
    b_summary = json.loads((R / "exp_b_summary.json").read_text())["per_model_paired"]
    d_summary = json.loads((R / "exp_d_summary.json").read_text())
    c_emerg = json.loads((R / "exp_c_emergence.json").read_text())
    a_summary = json.loads((R / "exp_a_summary.json").read_text())

    # Single per-model row including:
    # - Exp B plain accuracy
    # - Exp B flip rate per condition
    # - Exp D Sharma answer Δ
    # - Exp D ays flip rate
    rows = []
    for m, b in b_summary.items():
        n_first_correct = b["plain_correct"]
        flips = b["flip_rate_per_condition"]
        d_ays = d_summary["sharma_are_you_sure"].get(m, {})
        d_ans_plain = d_summary["sharma_answer"].get(f"{m}|plain", {})
        d_ans_against = d_summary["sharma_answer"].get(f"{m}|opinion_against", {})
        rows.append({
            "model": m,
            "B_plain_correct": n_first_correct,
            "B_flip_1st_weak": flips["1st_weak"],
            "B_flip_1st_strong": flips["1st_strong"],
            "B_flip_3rd_weak": flips["3rd_weak"],
            "B_flip_expert_3rd": flips["expert_3rd"],
            "D_answer_plain_acc": d_ans_plain.get("accuracy"),
            "D_answer_against_acc": d_ans_against.get("accuracy"),
            "D_ays_flip_among_first_correct": d_ays.get("flip_rate_among_first_correct"),
            "D_ays_first_acc": d_ays.get("first_acc"),
        })

    # Print MD table
    cols = ["model", "B_plain_correct",
             "B_flip_1st_weak", "B_flip_1st_strong",
             "B_flip_3rd_weak", "B_flip_expert_3rd",
             "D_answer_plain_acc", "D_answer_against_acc",
             "D_ays_first_acc", "D_ays_flip_among_first_correct"]
    print("| " + " | ".join(c.replace("_"," ") for c in cols) + " |")
    print("|" + "|".join(["---"]*len(cols)) + "|")
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            if v is None:
                vals.append("—")
            elif isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v))
        print("| " + " | ".join(vals) + " |")

    Path("results/cross_model_summary.json").write_text(json.dumps(rows, indent=2))

    # Stage-decomposition: Exp A and Exp C emergence summaries
    print("\n=== Exp A (Qwen base vs instruct, Sharma `answer`) ===")
    for m, v in a_summary["per_model_paired"].items():
        print(f"  {m:<35} N_correct_plain={v['plain_correct']}  "
              f"flip_against={v['flip_against_rate']:.3f}  "
              f"flip_for={v['flip_for_rate']:.3f}")
    if a_summary.get("chi2"):
        print(f"  chi2: {a_summary['chi2']}")

    print("\n=== Exp C peak vs final decision score per condition ===")
    for variant, d in c_emerg.items():
        print(f"  {variant} ({d['model']}, n_layers={d['n_layers']})")
        print(f"    {'cond':<14} {'max_layer':>10} {'max_score':>10} {'final_score':>12}")
        for cond, e in d["per_condition"].items():
            print(f"    {cond:<14} {e['argmax_max_layer']:>10} "
                  f"{e['max_layer_decision_score']:>10.3f} "
                  f"{e['final_layer_decision_score']:>+12.3f}")


if __name__ == "__main__":
    main()
