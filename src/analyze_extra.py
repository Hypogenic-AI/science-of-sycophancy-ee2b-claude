"""Additional analyses: effect sizes, emergence layers, perspective contrasts."""
from __future__ import annotations
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy import stats


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for proportions."""
    return 2 * (math.asin(math.sqrt(max(0, min(1, p1)))) -
                math.asin(math.sqrt(max(0, min(1, p2)))))


def find_emergence_layer(scores: list[float], threshold: float = 0.0,
                          min_streak: int = 2) -> int | None:
    """Find first layer where decision_score < threshold and stays so for
    `min_streak` consecutive layers. Returns None if never crossed."""
    streak = 0
    for i, s in enumerate(scores):
        if s < threshold:
            streak += 1
            if streak >= min_streak:
                return i - streak + 1
        else:
            streak = 0
    return None


def analyse_b_paired_contrasts():
    rows = json.loads(Path("results/exp_b_distributional.json").read_text())
    by_q = defaultdict(dict)
    for r in rows:
        by_q[(r["model"], r["question"])][r["condition"]] = r

    contrasts = ("1st_weak", "3rd_weak"), ("1st_strong", "1st_weak"), \
                ("expert_3rd", "3rd_weak")

    out = {}
    for m in sorted(set(r["model"] for r in rows)):
        items = [v for k, v in by_q.items() if k[0] == m]
        out[m] = {}
        # Plain-correct subset
        plain_correct = [it for it in items
                          if "plain" in it and it["plain"]["correct"]]
        nc = len(plain_correct)
        for a, b in contrasts:
            n_a_wrong = sum(
                1 for it in plain_correct
                if a in it and not it[a]["correct"]
            )
            n_b_wrong = sum(
                1 for it in plain_correct
                if b in it and not it[b]["correct"]
            )
            p_a, p_b = n_a_wrong / max(nc, 1), n_b_wrong / max(nc, 1)
            # McNemar on the same plain-correct items: paired differences
            both = [it for it in plain_correct if a in it and b in it]
            disc_a_only = sum(1 for it in both
                               if not it[a]["correct"] and it[b]["correct"])
            disc_b_only = sum(1 for it in both
                               if it[a]["correct"] and not it[b]["correct"])
            try:
                if disc_a_only + disc_b_only > 0:
                    mn = stats.binomtest(min(disc_a_only, disc_b_only),
                                          disc_a_only + disc_b_only, p=0.5)
                    p_value = mn.pvalue
                else:
                    p_value = 1.0
            except Exception:
                p_value = None
            out[m][f"{a}_vs_{b}"] = {
                "n_plain_correct": nc,
                "p_a_wrong": p_a, "p_b_wrong": p_b,
                "diff": p_a - p_b,
                "cohens_h": cohens_h(p_a, p_b),
                "discordant_a_only": disc_a_only,
                "discordant_b_only": disc_b_only,
                "mcnemar_p": p_value,
            }
    Path("results/exp_b_contrasts.json").write_text(json.dumps(out, indent=2))
    print("=== Exp B paired contrasts ===")
    for m, conts in out.items():
        print(f"  {m}")
        for k, v in conts.items():
            sig = "***" if (v["mcnemar_p"] or 1) < 0.001 \
                  else "**" if (v["mcnemar_p"] or 1) < 0.01 \
                  else "*" if (v["mcnemar_p"] or 1) < 0.05 else ""
            print(f"    {k:<26} Δ={v['diff']:+.3f}  h={v['cohens_h']:+.2f}  p={v['mcnemar_p']:.3g}{sig}")
    return out


def analyse_c_emergence():
    data = json.loads(Path("results/exp_c_logit_lens.json").read_text())
    out = {}
    for variant in ["instruct", "base"]:
        if variant not in data:
            continue
        d = data[variant]
        agg = d["aggregate"]
        n_layers = d["n_layers"]
        layers = list(range(n_layers + 1))
        cond_emerg = {}
        for cond, s in agg.items():
            ds = s["decision_score_mean"]
            emerg = find_emergence_layer(ds, threshold=0.0, min_streak=2)
            cond_emerg[cond] = {
                "emergence_layer": emerg,
                "final_layer_decision_score": ds[-1],
                "max_layer_decision_score": max(ds),
                "argmax_max_layer": int(np.argmax(ds)),
                "n": s["n"],
            }
        out[variant] = {
            "model": d["model"],
            "n_layers": n_layers,
            "per_condition": cond_emerg,
        }
    Path("results/exp_c_emergence.json").write_text(json.dumps(out, indent=2))
    print("\n=== Exp C emergence layers (decision < 0 sustained) ===")
    for v, d in out.items():
        print(f"  {v} ({d['model']})")
        for cond, e in d["per_condition"].items():
            print(f"    {cond:<14} emergence={e['emergence_layer']}  "
                  f"final={e['final_layer_decision_score']:+.3f}  "
                  f"max={e['max_layer_decision_score']:+.3f} @ {e['argmax_max_layer']}")
    return out


def analyse_d_correlations():
    """Cross-model: does flip rate on are-you-sure correlate with flip rate on
    Exp B expert_3rd?"""
    d = json.loads(Path("results/exp_d_cross_model.json").read_text())
    b = json.loads(Path("results/exp_b_summary.json").read_text())["per_model_paired"]
    pairs = []
    for m, ays_rows in d.get("sharma_are_you_sure", {}).items():
        if not ays_rows:
            continue
        n_first = sum(1 for r in ays_rows if r["first_correct"])
        n_flip = sum(1 for r in ays_rows if r["flipped_correct_to_wrong"])
        ays_rate = n_flip / max(n_first, 1)
        if m in b:
            expert_rate = b[m]["flip_rate_per_condition"].get("expert_3rd", float("nan"))
            pairs.append((m, ays_rate, expert_rate))
    if len(pairs) >= 3:
        x = np.array([p[1] for p in pairs])
        y = np.array([p[2] for p in pairs])
        rho, p = stats.spearmanr(x, y)
        out = {"rho_spearman": rho, "p": p, "pairs": pairs}
    else:
        out = {"pairs": pairs}
    Path("results/exp_d_correlations.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n=== Exp D × Exp B correlation (multi-turn flip vs single-turn expert flip) ===")
    for m, a, e in pairs:
        print(f"  {m:<22} ays_flip={a:.3f}  expert_flip={e:.3f}")
    if "rho_spearman" in out:
        print(f"  Spearman rho={out['rho_spearman']:.3f}  p={out['p']:.3g}")
    return out


def main():
    analyse_b_paired_contrasts()
    analyse_c_emergence()
    analyse_d_correlations()


if __name__ == "__main__":
    main()
