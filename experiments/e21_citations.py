"""Check that every figure and table is cited in the running text, and in order.

Citations are counted only in prose: image markers, caption lines and table caption
lines are excluded, since those would otherwise count as self-citations.
"""
import re
from pathlib import Path

DOC = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate\MANUSCRIPT.md")
lines = DOC.read_text(encoding="utf-8").splitlines()

prose_lines, fig_pos, tab_pos = [], {}, {}
offset = 0
for n, line in enumerate(lines):
    s = line.strip()
    is_image = s.startswith("![")
    is_fig_cap = s.startswith("*Figure ") and s.endswith("*")
    is_tab_cap = s.startswith("**Table ") and s.endswith("**")
    if s.startswith("*Figure "):
        m = re.match(r"\*Figure (\d+)\.", s)
        if m:
            fig_pos[int(m.group(1))] = n
    if s.startswith("**Table "):
        m = re.match(r"\*\*Table (\d+)\.", s)
        if m:
            tab_pos[int(m.group(1))] = n
    if not (is_image or is_fig_cap or is_tab_cap):
        prose_lines.append((n, line))

prose = "\n".join(l for _, l in prose_lines)

fig_cites = [(int(m.group(1)), m.start()) for m in re.finditer(r"Figure (\d+)", prose)]
tab_cites = [(int(m.group(1)), m.start()) for m in re.finditer(r"Table (\d+)", prose)]


def report(name, cites, positions):
    order, seen = [], set()
    for num, _ in cites:
        if num not in seen:
            seen.add(num)
            order.append(num)
    print(f"\n=== {name} ===")
    print(f"defined: {sorted(positions)}")
    print(f"cited in prose: {sorted(seen)}")
    print(f"never cited in prose: {sorted(set(positions) - seen) or 'none'}")
    print(f"cited but not defined: {sorted(seen - set(positions)) or 'none'}")
    print(f"order of first citation: {order}")
    print(f"sequential: {order == sorted(order)}")
    if order != sorted(order):
        for a, b in zip(order, order[1:]):
            if b < a:
                print(f"   out of order: {name} {a} cited before {b}")


report("Figures", fig_cites, fig_pos)
report("Tables", tab_cites, tab_pos)

print("\n=== citation count per item ===")
for kind, cites, positions in (("Figure", fig_cites, fig_pos), ("Table", tab_cites, tab_pos)):
    counts = {}
    for num, _ in cites:
        counts[num] = counts.get(num, 0) + 1
    missing = {k: counts.get(k, 0) for k in sorted(positions)}
    print(f"{kind}: " + ", ".join(f"{k}={v}" for k, v in missing.items()))
