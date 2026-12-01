"""E20 - consistency audit of the manuscript: cross-references, duplicates,
placeholders and sample-size arithmetic.

Run: python experiments/e20_audit.py
"""
import re
from collections import Counter
from pathlib import Path

DOC = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate\MANUSCRIPT.md")
text = DOC.read_text(encoding="utf-8")

print("=" * 78)
print("1. CROSS-REFERENCES")
print("=" * 78)

figs_defined = sorted({int(n) for n in re.findall(r"^!\[Figure (\d+)\]", text, re.M)})
figs_cited = sorted({int(n) for n in re.findall(r"Figure (\d+)", text)})
tabs_defined = sorted({int(n) for n in re.findall(r"^\*\*Table (\d+)\.", text, re.M)})
tabs_cited = sorted({int(n) for n in re.findall(r"Table (\d+)", text)})
eqs_defined = sorted({int(n) for n in re.findall(r"^\$\$(\d+)\|", text, re.M)})
eqs_cited = sorted({int(n) for n in re.findall(r"Equation \((\d+)\)", text)})
sections_cited = sorted({m for m in re.findall(r"Section (\d+\.\d+)", text)})
sections_defined = sorted({m for m in re.findall(r"^### (\d+\.\d+) ", text, re.M)})

print(f"figures  defined {figs_defined}")
print(f"         cited   {figs_cited}   unresolved: {sorted(set(figs_cited) - set(figs_defined))}")
print(f"tables   defined {tabs_defined}")
print(f"         cited   {tabs_cited}   unresolved: {sorted(set(tabs_cited) - set(tabs_defined))}")
print(f"equations defined {eqs_defined[0]}..{eqs_defined[-1]}   cited {eqs_cited}")
print(f"         unresolved: {sorted(set(eqs_cited) - set(eqs_defined))}")
print(f"sections cited   {sections_cited}")
print(f"         unresolved: {sorted(set(sections_cited) - set(sections_defined))}")
print(f"figures never cited in prose: {sorted(set(figs_defined) - set(figs_cited))}")
print(f"tables never cited in prose:  {sorted(set(tabs_defined) - set(tabs_cited))}")

print()
print("=" * 78)
print("2. DUPLICATED AND PLACEHOLDER TEXT")
print("=" * 78)
sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 60]
dupes = [s for s, c in Counter(sents).items() if c > 1]
print(f"duplicate sentences: {len(dupes)}")
for d in dupes:
    print("   DUP:", d[:110])
for token in ("TODO", "TBD", "XXX", "FIXME", "??", "lorem"):
    if token in text:
        print("   PLACEHOLDER:", token)

print()
print("=" * 78)
print("3. COMPARATIVE CLAIMS (read against Tables 3 and 5)")
print("=" * 78)
for m in re.finditer(r"[^.]*\b(strongest|best model|outperforms|beats|no deep model|marginally)\b[^.]*\.", text):
    s = " ".join(m.group(0).split())
    if len(s) < 40:
        continue
    print("  -", s[:190])

print()
print("=" * 78)
print("4. SAMPLE-SIZE ARITHMETIC")
print("=" * 78)
for label, pattern in (("train rows", r"8,976"), ("test rows", r"2,618"),
                       ("dataset rows", r"11,594"), ("station-months", r"11,880"),
                       ("stations", r"22 stations"), ("months", r"540 months")):
    print(f"  {label:15s} occurrences: {len(re.findall(pattern, text))}")
print(f"  8,976 + 2,618 = {8976 + 2618} (should equal 11,594)")
