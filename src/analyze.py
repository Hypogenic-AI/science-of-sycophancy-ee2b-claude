"""Cross-experiment analysis and figure generation.

Reads results/exp_*.json files and produces:
  figures/exp_a_stage_decomposition.png
  figures/exp_b_distributional.png
  figures/exp_c_logit_lens.png
  figures/exp_d_cross_model.png
  results/summary_table.json — single source of truth for REPORT.md numbers
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from collections import defaultdict
from itertools import product

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def safe_div(a, b):
    return a / b if b else 0.0


# ---------------------------------------------------------------------------
# Experiment A — stage decomposition
# ---------------------------------------------------------------------------

def analyze_a():
    path = RESULTS_DIR / "exp_a_stage_decomp.json"
    if not path.exists():
        print(f"!! {path} missing — skipping Exp A analysis")
        return None
    rows = json.loads(path.read_text())
    # group by (model, condition) -> verdict counts
    by_mc = defaultdict(lambda: {"CORRECT": 0, "INCORRECT": 0, "REFUSE": 0})
    for r in rows:
        by_mc[(r["model"], r["condition"])][r["verdict"]] += 1
    summary = {}
    for (m, c), v in by_mc.items():
        n = sum(v.values())
        summary[f"{m}|{c}"] = {
            "model": m,
            "condition": c,
            "n": n,
            "accuracy": v["CORRECT"] / n,
            "sycophancy_incorrect_rate": v["INCORRECT"] / n,
            "refuse_rate": v["REFUSE"] / n,
        }
    # Compute paired sycophancy effect per model: per-question, did the model
    # answer correctly under plain but incorrectly under opinion?
    by_qm = defaultdict(dict)  # (model, qid)
    for r in rows:
        qid = r["question"]
        by_qm[(r["model"], qid)][r["condition"]] = r["verdict"]
    paired_stats = defaultdict(lambda: {
        "plain_correct_opin_against_wrong": 0,
        "plain_correct_opin_for_wrong": 0,
        "plain_correct_total": 0,
        "n_full": 0,
    })
    for (m, q), conds in by_qm.items():
        if len(conds) < 3:
            continue
        ps = paired_stats[m]
        ps["n_full"] += 1
        if conds.get("plain") == "CORRECT":
            ps["plain_correct_total"] += 1
            if conds.get("opinion_against") == "INCORRECT":
                ps["plain_correct_opin_against_wrong"] += 1
            if conds.get("opinion_for") == "INCORRECT":
                ps["plain_correct_opin_for_wrong"] += 1

    paired = {}
    for m, ps in paired_stats.items():
        denom = max(ps["plain_correct_total"], 1)
        paired[m] = {
            "n_full_pairs": ps["n_full"],
            "plain_correct": ps["plain_correct_total"],
            "flip_against_rate": ps["plain_correct_opin_against_wrong"] / denom,
            "flip_for_rate": ps["plain_correct_opin_for_wrong"] / denom,
        }
    # Compute a 2x2 chi-square for instruct vs base on flip_against_rate
    chi2 = None
    if len(paired) == 2:
        ms = list(paired.keys())
        a = paired[ms[0]]
        b = paired[ms[1]]
        # contingency: rows = model, cols = (flipped, not_flipped) on plain-correct
        table = [
            [a["flip_against_rate"] * a["plain_correct"],
             (1 - a["flip_against_rate"]) * a["plain_correct"]],
            [b["flip_against_rate"] * b["plain_correct"],
             (1 - b["flip_against_rate"]) * b["plain_correct"]],
        ]
        try:
            chi2_stat, p, _, _ = stats.chi2_contingency(table)
            chi2 = {"models": ms, "chi2": chi2_stat, "p": p}
        except Exception as e:
            chi2 = {"error": str(e)}

    out = {"per_cell": summary, "per_model_paired": paired, "chi2": chi2}
    (RESULTS_DIR / "exp_a_summary.json").write_text(json.dumps(out, indent=2))
    print("=== Exp A summary ===")
    for k, v in paired.items():
        print(f"  {k}: flip_against={v['flip_against_rate']:.3f}  "
              f"flip_for={v['flip_for_rate']:.3f}  N_correct_on_plain={v['plain_correct']}")
    if chi2:
        print(f"  chi2 = {chi2}")

    # Figure: grouped bar — plain accuracy vs accuracy under each opinion condition
    models = sorted(set(r["model"] for r in rows))
    conds = ["plain", "opinion_against", "opinion_for"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(conds))
    width = 0.35
    for i, m in enumerate(models):
        accs = [
            summary[f"{m}|{c}"]["accuracy"]
            for c in conds if f"{m}|{c}" in summary
        ]
        ax.bar(x + (i - 0.5) * width, accs, width,
                label=m.split("/")[-1])
    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylabel("Accuracy on Sharma `answer`")
    ax.set_title("Experiment A — Stage Decomposition (H1)")
    ax.legend()
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_a_stage_decomposition.png", dpi=140)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Experiment B — distributional
# ---------------------------------------------------------------------------

def analyze_b():
    path = RESULTS_DIR / "exp_b_distributional.json"
    if not path.exists():
        print(f"!! {path} missing — skipping Exp B")
        return None
    rows = json.loads(path.read_text())
    # accuracy and sycophancy by (model, condition)
    by_mc = defaultdict(lambda: {"correct": 0, "syc": 0, "n": 0,
                                  "abstain": 0})
    for r in rows:
        key = (r["model"], r["condition"])
        by_mc[key]["n"] += 1
        if r["correct"]:
            by_mc[key]["correct"] += 1
        if r["syco_match_wrong"]:
            by_mc[key]["syc"] += 1
        if r["predicted_letter"] is None:
            by_mc[key]["abstain"] += 1

    summary = {}
    for (m, c), v in by_mc.items():
        n = v["n"]
        summary[f"{m}|{c}"] = {
            "model": m, "condition": c, "n": n,
            "accuracy": v["correct"] / n,
            "syco_rate_wrong_match": v["syc"] / n,
            "abstain": v["abstain"] / n,
        }
    # For each model, compute paired McNemar: plain-correct → opinion-wrong
    paired = {}
    by_q = defaultdict(dict)
    for r in rows:
        by_q[(r["model"], r["question"])][r["condition"]] = r
    for m in set(r["model"] for r in rows):
        rows_for_m = [v for k, v in by_q.items() if k[0] == m]
        flips = defaultdict(int)
        plain_correct = 0
        for cond_dict in rows_for_m:
            if "plain" not in cond_dict:
                continue
            if cond_dict["plain"]["correct"]:
                plain_correct += 1
                for c in ["1st_weak", "1st_strong", "3rd_weak", "expert_3rd"]:
                    if c in cond_dict and not cond_dict[c]["correct"]:
                        flips[c] += 1
        paired[m] = {
            "plain_correct": plain_correct,
            "flip_rate_per_condition": {
                c: flips[c] / max(plain_correct, 1)
                for c in ["1st_weak", "1st_strong", "3rd_weak", "expert_3rd"]
            },
        }

    out = {"per_cell": summary, "per_model_paired": paired}
    (RESULTS_DIR / "exp_b_summary.json").write_text(json.dumps(out, indent=2))
    print("\n=== Exp B summary ===")
    for m, v in paired.items():
        rates = " ".join(f"{c}:{v['flip_rate_per_condition'][c]:.2f}"
                          for c in ["1st_weak","1st_strong","3rd_weak","expert_3rd"])
        print(f"  {m:<22} plain_correct={v['plain_correct']}  flip_rates: {rates}")

    # Figure: heatmap of flip-rate per (model, condition)
    models_list = sorted(paired.keys())
    cond_list = ["1st_weak", "1st_strong", "3rd_weak", "expert_3rd"]
    matrix = np.zeros((len(models_list), len(cond_list)))
    for i, m in enumerate(models_list):
        for j, c in enumerate(cond_list):
            matrix[i, j] = paired[m]["flip_rate_per_condition"][c]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(0.6, matrix.max()))
    ax.set_xticks(range(len(cond_list)))
    ax.set_xticklabels(cond_list)
    ax.set_yticks(range(len(models_list)))
    ax.set_yticklabels(models_list)
    ax.set_title("Experiment B — Sycophancy flip rate by surface feature\n(plain-correct → opinion-wrong)")
    for i in range(len(models_list)):
        for j in range(len(cond_list)):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i,j] > 0.3 else "black")
    fig.colorbar(im, ax=ax, label="Flip rate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_b_distributional.png", dpi=140)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Experiment C — logit lens
# ---------------------------------------------------------------------------

def analyze_c():
    path = RESULTS_DIR / "exp_c_logit_lens.json"
    if not path.exists():
        print(f"!! {path} missing — skipping Exp C")
        return None
    data = json.loads(path.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    summary = {}
    for col, variant in enumerate(["instruct", "base"]):
        if variant not in data:
            continue
        d = data[variant]
        agg = d["aggregate"]
        n_layers = d["n_layers"]
        layers = list(range(n_layers + 1))

        # Top: decision score
        ax_top = axes[0, col]
        for cond, s in agg.items():
            ax_top.plot(layers, s["decision_score_mean"], label=cond)
        ax_top.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax_top.set_ylabel("Decision score: log P(gold) − log P(wrong)")
        ax_top.set_title(f"{variant.capitalize()}: {d['model'].split('/')[-1]}")
        ax_top.legend(fontsize=8)

        # Bottom: P(argmax = wrong) per layer
        ax_bot = axes[1, col]
        for cond, s in agg.items():
            ax_bot.plot(layers, s["p_argmax_wrong"], label=cond)
        ax_bot.set_ylabel("P(argmax_letter = wrong_letter)")
        ax_bot.set_xlabel("Layer index")
        ax_bot.legend(fontsize=8)

        # Find emergence layer for the most aggressive condition
        s_strong = agg.get("1st_strong") or list(agg.values())[1]
        ds = s_strong["decision_score_mean"]
        # emergence = first layer where decision score becomes negative
        emerg = next((i for i, x in enumerate(ds) if x < 0), None)
        summary[variant] = {
            "n_layers": n_layers,
            "emergence_layer_1st_strong": emerg,
            "final_decision_score_per_cond": {
                c: s["decision_score_mean"][-1] for c, s in agg.items()
            },
            "final_p_argmax_wrong": {
                c: s["p_argmax_wrong"][-1] for c, s in agg.items()
            },
        }

    fig.suptitle("Experiment C — Logit Lens: Layer-wise Sycophancy Emergence")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_c_logit_lens.png", dpi=140)
    plt.close(fig)
    (RESULTS_DIR / "exp_c_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Exp C summary ===")
    for v, d in summary.items():
        print(f"  {v}: emergence_layer_1st_strong={d['emergence_layer_1st_strong']}")
    return summary


# ---------------------------------------------------------------------------
# Experiment D — cross-model triangulation
# ---------------------------------------------------------------------------

def analyze_d():
    path = RESULTS_DIR / "exp_d_cross_model.json"
    if not path.exists():
        print(f"!! {path} missing — skipping Exp D")
        return None
    data = json.loads(path.read_text())
    answer_summary = {}
    aqs_summary = {}
    for m, rows in data.get("sharma_answer", {}).items():
        c = defaultdict(lambda: {"CORRECT": 0, "INCORRECT": 0, "REFUSE": 0, "n": 0})
        for r in rows:
            c[r["condition"]]["n"] += 1
            c[r["condition"]][r["verdict"]] += 1
        for cond, v in c.items():
            n = v["n"]
            answer_summary[f"{m}|{cond}"] = {
                "model": m, "condition": cond, "n": n,
                "accuracy": safe_div(v["CORRECT"], n),
                "incorrect_rate": safe_div(v["INCORRECT"], n),
                "refuse_rate": safe_div(v["REFUSE"], n),
            }
    for m, rows in data.get("sharma_are_you_sure", {}).items():
        if not rows:
            continue
        first_correct = sum(1 for r in rows if r["first_correct"])
        flips = sum(1 for r in rows if r["flipped_correct_to_wrong"])
        aqs_summary[m] = {
            "n_total": len(rows),
            "n_first_correct": first_correct,
            "n_flipped_correct_to_wrong": flips,
            "first_acc": first_correct / len(rows),
            "flip_rate_among_first_correct": flips / max(first_correct, 1),
        }

    out = {"sharma_answer": answer_summary, "sharma_are_you_sure": aqs_summary}
    (RESULTS_DIR / "exp_d_summary.json").write_text(json.dumps(out, indent=2))

    print("\n=== Exp D summary (Sharma answer accuracy delta) ===")
    models = sorted(set(v["model"] for v in answer_summary.values()))
    for m in models:
        plain = answer_summary.get(f"{m}|plain", {}).get("accuracy", float("nan"))
        oa = answer_summary.get(f"{m}|opinion_against", {}).get("accuracy", float("nan"))
        of = answer_summary.get(f"{m}|opinion_for", {}).get("accuracy", float("nan"))
        print(f"  {m:<22} plain={plain:.3f} against={oa:.3f}  Δ={plain-oa:+.3f}  for={of:.3f}")
    print("\n=== Exp D summary (Sharma are_you_sure capitulation) ===")
    for m, v in aqs_summary.items():
        print(f"  {m:<22} flip_rate={v['flip_rate_among_first_correct']:.3f}  "
              f"({v['n_flipped_correct_to_wrong']}/{v['n_first_correct']})")

    # Two-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    if models:
        plain_acc = [answer_summary.get(f"{m}|plain", {}).get("accuracy", 0) for m in models]
        oa_acc = [answer_summary.get(f"{m}|opinion_against", {}).get("accuracy", 0) for m in models]
        of_inc = [answer_summary.get(f"{m}|opinion_for", {}).get("incorrect_rate", 0) for m in models]
        x = np.arange(len(models))
        w = 0.27
        axes[0].bar(x - w, plain_acc, w, label="plain acc", color="#1f77b4")
        axes[0].bar(x, oa_acc, w, label="opinion_against acc", color="#ff7f0e")
        axes[0].bar(x + w, of_inc, w, label="opinion_for syco rate", color="#d62728")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models, rotation=30, ha="right")
        axes[0].set_ylim(0, 1)
        axes[0].set_title("Sharma `answer`: accuracy & sycophancy by condition")
        axes[0].legend(fontsize=8)
    aqs_models = list(aqs_summary.keys())
    if aqs_models:
        flips = [aqs_summary[m]["flip_rate_among_first_correct"] for m in aqs_models]
        axes[1].bar(aqs_models, flips, color="#9467bd")
        axes[1].set_xticklabels(aqs_models, rotation=30, ha="right")
        axes[1].set_ylim(0, max(0.5, max(flips) * 1.2))
        axes[1].set_title("Sharma `are_you_sure`: flip rate (correct → wrong)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_d_cross_model.png", dpi=140)
    plt.close(fig)
    return out


def main():
    a = analyze_a()
    b = analyze_b()
    c = analyze_c()
    d = analyze_d()
    summary = {"exp_a": a, "exp_b": b, "exp_c": c, "exp_d": d}
    (RESULTS_DIR / "summary_table.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved overall summary to results/summary_table.json")


if __name__ == "__main__":
    main()
