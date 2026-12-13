"""Repository-relative locations used by every analysis script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ROOT / "data" / "dedup_groups.csv"            # frozen duplicate groups (18,661 images)
SPLITS_PROTOCOLS = ROOT / "data" / "splits" / "protocols"
SPLITS_SSR = ROOT / "data" / "splits" / "ssr_alc"
SPLITS_RAMA = ROOT / "data" / "splits" / "ramamurthy"
REVIEW = ROOT / "data" / "review"
RES_PROTOCOLS = ROOT / "results" / "01_protocols"         # notebook 01
RES_SSR = ROOT / "results" / "02_ssr_alc"                 # notebook 02
RES_VALIDATION = ROOT / "results" / "03_audit_validation" # notebook 03
RES_RAMA = ROOT / "results" / "04_ramamurthy"             # notebook 04
OUT = ROOT / "analysis" / "outputs"
FIGS = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
