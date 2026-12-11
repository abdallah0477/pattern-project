"""Check results.txt / time.txt against the required format, and score them if labels are given.

python tools/check_outputs.py <data_dir> [labels.txt]   (run in the directory that holds results.txt and time.txt)
"""
import re
import sys
from pathlib import Path

data_dir = Path(sys.argv[1])
n = sum(1 for p in data_dir.iterdir() if re.fullmatch(r"\d+\.csv", p.name))
res = Path("results.txt").read_text().splitlines()
tim = Path("time.txt").read_text().splitlines()
errs = []
if len(res) != n:
    errs.append(f"results.txt has {len(res)} lines, expected {n}")
if len(tim) != n:
    errs.append(f"time.txt has {len(tim)} lines, expected {n}")
errs += [f"results.txt line {i}: {v!r}" for i, v in enumerate(res, 1) if not re.fullmatch(r"[0-5]", v)]
errs += [f"time.txt line {i}: {v!r}" for i, v in enumerate(tim, 1) if not re.fullmatch(r"\d+\.\d{3}", v)]
print("format OK" if not errs else "FORMAT ERRORS:\n  " + "\n  ".join(errs[:20]))
if len(sys.argv) > 2 and not errs:
    y = Path(sys.argv[2]).read_text().split()
    acc = sum(a == b for a, b in zip(res, y)) / len(y)
    t = [float(v) for v in tim]
    print(f"accuracy {acc:.2%} on {len(y)} samples; time mean {sum(t) / len(t) * 1e3:.2f} ms, max {max(t) * 1e3:.1f} ms")
sys.exit(1 if errs else 0)
