#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
FINAL_W=1.0

pip install -q -r requirements.txt
python src/make_split.py
python src/train_biencoder.py
python src/train_reranker.py
python src/predict.py --final_w "$FINAL_W"
