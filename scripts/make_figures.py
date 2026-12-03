"""Redraw reports/milestone2/figures/*.png from the saved results.pkl in a few seconds (no model refitting).

    python scripts/make_figures.py
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_milestone2 import OUT, RESULTS_FILE, figures  # noqa: E402
from src.library_models import comparison  # noqa: E402

if __name__ == "__main__":
    with RESULTS_FILE.open("rb") as f:
        bundle = pickle.load(f)
    preds, table = comparison(bundle)
    figures(bundle["weekly"], preds, table, bundle, OUT / "figures")
    print(f"Figures saved to {OUT / 'figures'}")
