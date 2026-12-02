"""E27 - M1 verification, importable by E14.

`run_checks()` returns a list of (name, ok, detail) so the same assertions can be
executed standalone or as part of the standard manuscript verification.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "results" / "metrics"


def run_checks(root: Path | None = None):
    root = Path(root) if root else ROOT
    met = root / "results" / "metrics"
    md = (root / "MANUSCRIPT.md").read_text(encoding="utf-8")
    checks = []

    def chk(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    dm = pd.read_csv(met / "e6_stationwise_dm.csv")
    st = pd.read_csv(met / "e6_stationwise_tests.csv")
    bo = pd.read_csv(met / "e6_clustered_bootstrap.csv")

    chk("M1/A1 dm rows == 24", len(dm) == 24, len(dm))
    chk("M1/A2 station rows == 528", len(st) == 528, len(st))
    chk("M1/A3 targets", set(dm.target) == {"rh", "tmean"}, sorted(set(dm.target)))
    chk("M1/A4 contrasts", dm.groupby(["model", "reference"]).ngroups == 2)
    chk("M1/A5 folds == 6", dm.split.nunique() == 6, dm.split.nunique())
    chk("M1/A6 22 stations per row", bool((dm.n_stations == 22).all()))
    chk("M1/A7 no duplicate rows", not dm.duplicated(["target", "model", "reference", "split"]).any())
    chk("M1/A8 p-values in [0,1]", bool(st.p_raw.between(0, 1).all()))
    ok = st.p_raw.notna()
    chk("M1/A9 Holm >= raw", bool((st.p_holm[ok] >= st.p_raw[ok] - 1e-12).all()))
    cnt = (st.groupby(["target", "model", "reference", "split"]).significant.sum()
             .rename("n").reset_index())
    mrg = dm.merge(cnt, on=["target", "model", "reference", "split"])
    chk("M1/A10 counts match station file", bool((mrg.n == mrg.stations_sig_holm).all()))

    chk("M1/B1 bootstrap rows == 24", len(bo) == 24)
    chk("M1/B2 replicates == 2000", bool((bo.n_boot == 2000).all()))
    chk("M1/B3 diff arithmetic", bool(np.allclose(bo.rmse_model - bo.rmse_ref, bo["diff"], atol=2e-3)))
    sign = np.sign(bo.ci_lo) == np.sign(bo.ci_hi)
    chk("M1/B4 flags match interval signs", bool((sign == bo.ci_excludes_zero).all()))
    t_cnn = bo[(bo.target == "tmean") & (bo.model == "cnn_lstm")]
    chk("M1/B5 T CNN-LSTM folds excluding zero == 5", int(t_cnn.ci_excludes_zero.sum()) == 5,
        int(t_cnn.ci_excludes_zero.sum()))

    t5 = md.split("**Table 5.")[1].split("**Table 6")[0] if "**Table 5." in md else ""
    chk("M1/C1 Table 5 appears once", md.count("**Table 5.") == 1)
    chk("M1/C2 station column present", "stations significant (of 22)" in t5)
    chk("M1/C3 no pooled column", "DM-significant" not in t5)
    chk("M1/C4 all station counts in Table 5",
        all(f"{r.stations_sig_holm}/22" in t5 for _, r in dm.iterrows()))
    # One interval is deliberately withdrawn (WF3, temperature, CNN-LSTM vs SARIMA):
    # the bootstrap distribution for that cell is displaced from its point estimate.
    withdrawn = (bo.target == "tmean") & (bo.model == "cnn_lstm") & (bo.split == "wf3_2017_2019")
    reported = bo[~withdrawn]
    chk("M1/C5 all reported CIs in Table 5",
        all(f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}]" in t5 for _, r in reported.iterrows()),
        f"{len(reported)} of {len(bo)} cells")
    chk("M1/C5b withdrawn interval marked, point estimate retained",
        "not reported" in t5 and "0.19" in t5)
    chk("M1/C6 footnote explains both questions", "Two questions are answered here" in t5)

    chk("M1/D1 no '6/6' anywhere", "6/6" not in md, md.count("6/6"))
    chk("M1/D2 no 'DM-significant' anywhere", "DM-significant" not in md, md.count("DM-significant"))
    chk("M1/D3 abstract names the bootstrap", "station-clustered bootstrap" in md)
    chk("M1/D4 methods mention Holm", "Holm" in md)
    chk("M1/D5 methods mention 2,000 replicates", "2,000 replicates" in md)
    chk("M1/D6 limitations mention 22 clusters", "22 station clusters" in md)
    chk("M1/D7 limitations mention 12-month block", "twelve-month block" in md)
    return checks


def main() -> int:
    checks = run_checks()
    fails = sum(1 for _, ok, _ in checks if not ok)
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(f"\nM1 checks: {len(checks) - fails}/{len(checks)} passed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
