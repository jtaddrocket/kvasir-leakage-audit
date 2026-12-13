"""Run one training job of the Ramamurthy re-evaluation on the GPU given by CUDA_VISIBLE_DEVICES."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--job", required=True)
args = ap.parse_args()
sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402
import rama as R  # noqa: E402

work = Path(args.work)
job = json.loads(Path(args.job).read_text())
recipe = dict(R.RECIPE)
if os.environ.get("RAMA_RECIPE"):
    recipe.update(json.loads(os.environ["RAMA_RECIPE"]))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pretrained = os.environ.get("RAMA_PRETRAINED", "1") == "1"
try:
    R.train_job(job, work, device, recipe=recipe, pretrained=pretrained, log=lambda m: print(m, flush=True))
except Exception:
    traceback.print_exc()
    sys.exit(1)
