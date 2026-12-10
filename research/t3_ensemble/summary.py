"""Rebuild the leaderboard tables of results/SUMMARY.md from leaderboard.json (+ latency.json, inner.json).
The hand-written parts of SUMMARY.md live in results/summary_notes.md and are inserted on top."""
import json

import ens_core as E

LB = E.lb_snapshot()
LAT = json.load(open(E.OUT / "latency.json")) if (E.OUT / "latency.json").exists() else {}
INNER = json.load(open(E.OUT / "inner.json")) if (E.OUT / "inner.json").exists() else {}
NOTES = (E.OUT / "summary_notes.md").read_text() if (E.OUT / "summary_notes.md").exists() else ""


def fmt(v, sd=True):
    return f"{v[0]:.2f} ± {v[1]:.2f}" if sd and v[1] else f"{v[0]:.2f}"


def table(tag, keys=None, sort="clean"):
    rows = [(k.split("::", 1)[1], v) for k, v in LB.items() if v["tag"] == tag and (keys is None or k.split("::", 1)[1] in keys)]
    rows.sort(key=lambda kv: -kv[1][sort][0])
    out = [f"| config | inner J | clean A→B | clean B→A | clean avg | McNemar vs SVM (b/c, p) | stress mean | p5 | "
           f"held-out | sit/stand R | latency µs | verdicts vs SVM |", "|" + "---|" * 12]
    for nm, v in rows:
        mc = "; ".join(f"{a}/{b}, {p:.2f}" for a, b, p in v["mcnemar"])
        lat = LAT.get(nm, {}).get("total_us")
        j = v.get("inner_J")
        out.append(f"| {nm} | {'' if j is None else f'{j:.2f}'} | {v['clean_AB'][0]:.2f} | {v['clean_BA'][0]:.2f} | "
                   f"{fmt(v['clean'])} | {mc} | {fmt(v['st_mean'])} | {fmt(v['st_p5'])} | {v['hold'][0]:.2f} | "
                   f"{v['rec'][3]:.1f}/{v['rec'][4]:.1f} | {'' if lat is None else f'{lat:.0f}'} | "
                   f"{', '.join(v['verdicts'])} |")
    return out


tags = sorted({v["tag"] for v in LB.values()}, key=lambda t: (not t.startswith("confirm"), t))
L = [NOTES, ""]
for t in tags:
    L += [f"## Leaderboard: {t}", "", *table(t), ""]
(E.OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")
print(f"SUMMARY.md: {len(LB)} entries, tags {tags}")
