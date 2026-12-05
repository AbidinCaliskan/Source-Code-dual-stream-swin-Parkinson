from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dsswin.utils import ensure_dir, load_config, set_seed  # noqa: E402


def parse_args(description: str, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"), help="YAML configuration file")
    p.add_argument("--data", default=None, help="path to the Kaggle CSV file (overrides data.csv_path)")
    p.add_argument("--out", default=None, help="output directory (overrides output_dir)")
    if extra:
        extra(p)
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.data:
        cfg["data"]["csv_path"] = args.data
    if args.out:
        cfg["output_dir"] = args.out
    out = ensure_dir(cfg["output_dir"])
    set_seed(int(cfg.get("seed", 0)))
    return args, cfg, out
