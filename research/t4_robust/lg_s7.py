"""PREREG addendum 12: S7 = final reference after S6 with colsample_bytree 0.15.  python lg_s7.py [jobs]"""
import json
import sys

import lg_steps
from lg_steps import LOG, gate, log, run
from t4h import RES

lg_steps.JOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 14
st = json.loads((RES / "lg_steps.json").read_text())
ref = st["final"]
cand = ref + "_c15"
log(f"== S7 colsample 0.15: {cand} vs reference {ref}")
run(cand)
ok, row, lat = gate(cand, ref)
st["steps"].append(["S7 colsample 0.15", cand, ok, row, lat])
st["final_s7"] = cand if ok else ref
log(f"FINAL LGf after S7 = {st['final_s7']}")
(RES / "lg_steps.json").write_text(json.dumps(st, indent=1, default=str))
(RES / "lg_s7.md").write_text("\n".join(LOG) + "\n")
