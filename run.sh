#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
FINAL_W=0.5

pip install -q -r requirements.txt
python src/make_split.py
python src/train_biencoder.py
python src/train_reranker.py
python src/train_review_encoder.py
python src/predict.py --rev_encoder checkpoints/review_encoder --dual --dual_cand --n_cand 100 --ce_dual 0.25 --dense_w 1.5 --final_w "$FINAL_W"
