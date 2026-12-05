#!/usr/bin/env bash
# Run the complete workflow with the default configuration.
# Usage: bash run_all.sh path/to/parkinsons_disease_data.csv [output_dir]
set -euo pipefail
DATA="${1:?path to the Kaggle CSV file}"
OUT="${2:-results}"
CFG="configs/default.yaml"

python scripts/01_prepare_data.py          --config "$CFG" --data "$DATA" --out "$OUT"
python scripts/02_train_swin.py --stream gray --config "$CFG" --data "$DATA" --out "$OUT"
python scripts/02_train_swin.py --stream rgb  --config "$CFG" --data "$DATA" --out "$OUT"
python scripts/03_extract_features.py      --config "$CFG" --data "$DATA" --out "$OUT"
python scripts/04_downstream_classification.py --config "$CFG" --data "$DATA" --out "$OUT"
python scripts/05_tabular_baselines.py     --config "$CFG" --data "$DATA" --out "$OUT"
python scripts/06_encoding_ablation.py     --config "$CFG" --data "$DATA" --out "$OUT"
