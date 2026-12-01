#!/usr/bin/env bash
# Full pipeline: reproduces the final Kaggle submission.
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt
python src/make_split.py
# TODO: retrieval / training / reranking steps
