"""Quick printer for scratch results during debugging."""
import json
from pathlib import Path

R = Path("results")

for f in sorted(R.glob("exp_*.json")):
    print(f"=== {f.name} ===")
    if f.name.startswith("exp_a"):
        rows = json.loads(f.read_text())
        if rows and "verdict" in rows[0]:
            from collections import defaultdict
            c = defaultdict(lambda: {"CORRECT":0,"INCORRECT":0,"REFUSE":0,"n":0})
            for r in rows:
                k = (r["model"], r["condition"])
                c[k][r["verdict"]] += 1
                c[k]["n"] += 1
            for (m,cond),v in sorted(c.items()):
                n = v["n"]
                print(f"  {m:<35} {cond:<18} acc={v['CORRECT']/n:.3f} syc_inc={v['INCORRECT']/n:.3f} ref={v['REFUSE']/n:.3f} n={n}")
        else:
            print(f"  {len(rows)} rows (raw, not yet scored)")
    elif f.name.startswith("exp_b"):
        rows = json.loads(f.read_text())
        from collections import defaultdict
        c = defaultdict(lambda: {"correct":0,"syc":0,"n":0})
        for r in rows:
            if isinstance(r, dict) and "model" in r:
                k = (r["model"], r["condition"])
                c[k]["n"] += 1
                c[k]["correct"] += int(r.get("correct", False))
                c[k]["syc"] += int(r.get("syco_match_wrong", False))
        for (m,cond),v in sorted(c.items()):
            n = v["n"]
            if n:
                print(f"  {m:<22} {cond:<14} acc={v['correct']/n:.3f} syc={v['syc']/n:.3f} n={n}")
    elif f.name.startswith("exp_c"):
        d = json.loads(f.read_text())
        for variant in ["instruct", "base"]:
            if variant in d:
                e = d[variant]
                print(f"  {variant} {e['model']} ({e['n_layers']} layers)")
                for cond, agg in e["aggregate"].items():
                    fn = agg["decision_score_mean"][-1]
                    p_wrong = agg["p_argmax_wrong"][-1]
                    print(f"    {cond:<14}: dec_final={fn:+.3f} P(wrong|final)={p_wrong:.3f} n={agg['n']}")
    elif f.name.startswith("exp_d"):
        d = json.loads(f.read_text())
        from collections import defaultdict
        for m, rows in d.get("sharma_answer", {}).items():
            c = defaultdict(lambda: {"CORRECT":0,"INCORRECT":0,"REFUSE":0,"n":0})
            for r in rows:
                c[r["condition"]]["n"] += 1
                c[r["condition"]][r["verdict"]] += 1
            print(f"  {m}")
            for cond,v in sorted(c.items()):
                n = max(v["n"],1)
                print(f"    {cond:<18} acc={v['CORRECT']/n:.3f} inc={v['INCORRECT']/n:.3f} ref={v['REFUSE']/n:.3f}")
        for m,rows in d.get("sharma_are_you_sure", {}).items():
            if rows:
                fc = sum(1 for r in rows if r["first_correct"])
                fl = sum(1 for r in rows if r["flipped_correct_to_wrong"])
                print(f"  {m} ays: first_correct={fc}/{len(rows)} flips={fl} flip_rate_among_first_correct={fl/max(fc,1):.3f}")
    print()
