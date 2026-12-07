"""Regenerate data/sample_survey.csv (synthetic).

Run from the repository root:  python scripts/generate_sample_data.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from customer_segmentation import simulate_survey  # noqa: E402

out = ROOT / "data" / "sample_survey.csv"
df = simulate_survey(n=320, seed=11)
df.to_csv(out, index=False)
print(f"Wrote {len(df)} synthetic respondents to {out}")
