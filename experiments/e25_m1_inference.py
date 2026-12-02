"""E25 - run the panel-aware inference directly (wrapper over bdclimate.inference).

The official pipeline now produces the same outputs through experiments/e6_significance.py.
This script remains as a standalone entry point for the inference step.

Run: python experiments/e25_m1_inference.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bdclimate.inference import run_all  # noqa: E402


def main():
    summary, stations, boot = run_all(ROOT)
    out = ROOT / "results" / "metrics"
    summary.to_csv(out / "e25_stationwise_dm.csv", index=False)
    stations.to_csv(out / "e25_stationwise_tests.csv", index=False)
    boot.to_csv(out / "e25_clustered_bootstrap.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
