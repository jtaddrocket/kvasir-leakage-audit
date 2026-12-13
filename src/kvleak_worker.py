"""Run a shard of training jobs on one GPU.

Usage: python kvleak_worker.py --work WORK_DIR --jobs jobs.json --gpu 0 --shard 0 --n_shards 2
Each job: {"run": "<protocol>__<model>__f<k>", "protocol", "model", "fold", "split_csv", "external": {name: csv}}
A job whose result.json exists is skipped, so the worker can be restarted at any time.
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--jobs", required=True)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--n_shards", type=int, default=1)
ap.add_argument("--pretrained", type=int, default=1)
ap.add_argument("--recipe_json", default=None)
args = ap.parse_args()
os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))

sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import kvleak as K  # noqa: E402

work = Path(args.work)
jobs = json.loads(Path(args.jobs).read_text())
mine = [j for i, j in enumerate(jobs) if i % args.n_shards == args.shard]
recipe = dict(K.TRAIN_RECIPE)
if args.recipe_json:
    recipe.update(json.loads(Path(args.recipe_json).read_text()))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log_file = open(work / "logs" / f"worker_{args.shard}.log", "a", buffering=1)


def log(msg):
    print(msg, flush=True)
    log_file.write(msg + "\n")


log(f"[worker {args.shard}] device={device} jobs={len(mine)}")
for j in mine:
    if (work / "runs" / j["run"] / "result.json").exists():
        log(f"[skip] {j['run']}")
        continue
    try:
        split = pd.read_csv(j["split_csv"])
        classes = json.loads(Path(j["classes_json"]).read_text())
        ext = {k: pd.read_csv(v) for k, v in (j.get("external") or {}).items()}
        K.train_and_evaluate(j["run"], j["model"], split, classes, j["cache_file"], work / "runs", device,
                             seed=j.get("seed", 42), pretrained=bool(args.pretrained), recipe=recipe,
                             external=ext, log=log)
    except Exception:
        log(f"[error] {j['run']}\n{traceback.format_exc()}")
    finally:
        torch.cuda.empty_cache()
log(f"[worker {args.shard}] finished")
