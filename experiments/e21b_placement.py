"""Check that each citation precedes the figure or table it refers to."""
import re
from pathlib import Path

DOC = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate\MANUSCRIPT.md")
lines = DOC.read_text(encoding="utf-8").splitlines()

img_line, fig_cap, tab_cap = {}, {}, {}
for n, line in enumerate(lines):
    s = line.strip()
    m = re.match(r"!\[Figure (\d+)\]", s)
    if m:
        img_line[int(m.group(1))] = n
    m = re.match(r"\*Figure (\d+)\.", s)
    if m:
        fig_cap[int(m.group(1))] = n
    m = re.match(r"\*\*Table (\d+)\.", s)
    if m:
        tab_cap[int(m.group(1))] = n

prose_idx = [
    n for n, line in enumerate(lines)
    if not line.strip().startswith("![")
    and not line.strip().startswith("*Figure ")
    and not line.strip().startswith("**Table ")
]

first_fig, first_tab = {}, {}
for n in prose_idx:
    for m in re.finditer(r"Figure (\d+)", lines[n]):
        first_fig.setdefault(int(m.group(1)), n)
    for m in re.finditer(r"Table (\d+)", lines[n]):
        first_tab.setdefault(int(m.group(1)), n)

print("figure | first citation line | image line | cited before figure")
bad = 0
for f in sorted(img_line):
    c, i = first_fig.get(f), img_line[f]
    ok = c is not None and c <= i
    bad += (not ok)
    print(f"  {f:2d}   | {str(c):>5s} | {i:>5d} | {'yes' if ok else 'NO'}")

print("\ntable | first citation line | caption line | cited before table")
for t in sorted(tab_cap):
    c, i = first_tab.get(t), tab_cap[t]
    ok = c is not None and c <= i
    bad += (not ok)
    print(f"  {t:2d}   | {str(c):>5s} | {i:>5d} | {'yes' if ok else 'NO'}")

print(f"\nitems whose citation follows the object: {bad}")
