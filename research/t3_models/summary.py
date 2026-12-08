"""Compare the stage winners and notable alternatives directly against R0 (the T2 baseline), so drift
accumulated through the stage-by-stage EQUIV picks is visible. Reads results/stage*.json only.

Run: python research/t3_models/summary.py
"""
import harness as H

OUT = H.HERE / "results"
S = {s: H.load(OUT / f"stage{s}.json") for s in ("1", "2a", "2b", "2c", "2d")}
pool = {}
for s, R in S.items():
    for k, v in {**R["ref"], **R["cands"]}.items():
        pool.setdefault(k if k.startswith("R0") else f"[{s}] {k}", v)
r0 = S["1"]["ref"]["R0 T2 baseline (auto ES)"]

# finalists: every stage winner + the best-p5 candidate overall + best p5 under 2.5 ms
winners = [f"[{s}] {S[s]['_ref_next']['name']}" for s in ("1", "2a", "2b", "2c", "2d")]
cands = {k: v for k, v in pool.items() if not k.startswith("R0")}
cmp = {k: H.compare(v, r0) for k, v in cands.items()}
ok = [k for k in cands if cmp[k]["verdict"] in ("ADOPT", "EQUIV")]
best_p5 = max(ok, key=lambda k: cands[k]["st_p5"])
fast = [k for k in ok if cands[k]["latency_us"] <= 2500]
best_fast = max(fast, key=lambda k: cands[k]["st_p5"]) if fast else None
adopt_fast = sorted([k for k in cands if cmp[k]["verdict"] == "ADOPT"], key=lambda k: cands[k]["latency_us"])[:3]
show = list(dict.fromkeys([w for w in winners if w in pool] + [best_p5] + ([best_fast] if best_fast else []) + adopt_fast))

L = ["# T3 steps 1-2 summary: finalists vs the T2 baseline (R0)", "",
     "Every row is compared with R0 directly (not with the previous stage), with the same pre-registered rule.", "",
     *H.HEADER, H.row("R0 T2 baseline (300 trees, auto ES)", r0)]
L += [H.row(k, pool[k], r0) for k in show]
L += ["", f"Candidates evaluated in stages 1-2d: {len(cands)}. ADOPT vs R0: "
      f"{sum(c['verdict'] == 'ADOPT' for c in cmp.values())}; EQUIV: {sum(c['verdict'] == 'EQUIV' for c in cmp.values())}.",
      "", "Stage winners (chain): " + " -> ".join(winners), "",
      "Parameters of the shown rows:", ""]
L += [f"- {k}: `{ {p: v for p, v in pool[k]['params'].items() if p not in ('random_state', 'early_stopping')} }`" for k in show]
(OUT / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
