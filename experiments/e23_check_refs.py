"""Verify that every reference is cited and every citation resolves."""
import re
from pathlib import Path

DOC = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate\MANUSCRIPT.md")
text = DOC.read_text(encoding="utf-8")

body, _, refs_text = text.partition("## References")

defined = {int(m.group(1)) for m in re.finditer(r"^\[(\d+)\] ", refs_text, re.M)}
cited = set()
for m in re.finditer(r"\[(\d+(?:,\d+)*)\]", body):
    for part in m.group(1).split(","):
        cited.add(int(part))

print("references defined:", len(defined), sorted(defined))
print("cited in text:", sorted(cited))
print("defined but never cited:", sorted(defined - cited) or "none")
print("cited but not defined:", sorted(cited - defined) or "none")

# chronological order of the reference list
years = [int(m.group(1)) for m in re.finditer(r"\((\d{4})\)\.$", refs_text, re.M)]
print("years in reference list:", years)
print("chronological:", years == sorted(years))

# citations must not appear inside the reference list itself
print("total bracket citations in body:", len(re.findall(r"\[\d", body)))
