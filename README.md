# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of one product, return the top-10 product IDs from a 50,000-item catalog (Recall@10).

## Final pipeline
1. **Candidates**: fine-tuned bi-encoder (Contriever-MSMARCO, InfoNCE with BM25 hard negatives) + BM25, merged with reciprocal rank fusion (top-50).
2. **Rerank**: cross-encoder (MiniLM-L6 MS MARCO) fine-tuned with a listwise softmax learning-to-rank loss.
3. **Review matching**: test reviews are matched to the reviews of training products with the bi-encoder; final score = `softmax(reranker) + w * softmax(review similarity / tau)`.

## Environment
- Python 3.10+, one GPU (tested on NVIDIA L4 24GB, AWS SageMaker `conda_pytorch`)
- `pip install -r requirements.txt`

## Data
Put the provided files in `data/`:
```
data/catalog.json
data/train_gold.json
data/test_queries.json
data/category_taxonomy.txt
```

## Reproduce the final submission
```bash
bash run.sh
```
Output: `outputs/2024320364_final.csv`.

Steps run by `run.sh`:
| Script | Output |
|---|---|
| `src/make_split.py` | `data/split_train.json` (18,000), `data/split_valid.json` (2,000) |
| `src/train_biencoder.py` | `checkpoints/biencoder` |
| `src/train_reranker.py` | `checkpoints/reranker` |
| `src/predict.py --final_w W` | `outputs/ft_dense.csv`, `outputs/rerank.csv`, `outputs/final_w*.csv`, `outputs/2024320364_final.csv` |

Trained checkpoints: [checkpoints.zip](https://drive.google.com/file/d/1ESS17LszCcY-hTOtPADsPAdcpyeJJKbT/view?usp=sharing). To skip training, unzip it in the project root (creates `checkpoints/biencoder`, `checkpoints/reranker`) and run:
```bash
python src/make_split.py && python src/predict.py --final_w 0.5
```

## Baselines (results table)
```bash
python src/bm25.py                                              # BM25
python src/bm25.py --exclude_train --out outputs/bm25_excl.csv  # BM25, train items removed
python src/bm25.py --add_reviews --out outputs/bm25_rev.csv     # BM25, train reviews appended
python src/bm25_fusion.py --weights 0.05 0.1 0.2                # BM25 metadata + review index fusion
python src/dense.py                                             # zero-shot dense (Contriever-MSMARCO)
```

## Notes
- Seeds fixed to 42 (`random`, `numpy`, `torch`, `torch.cuda`).
- Pretrained models: `facebook/contriever-msmarco` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (trained on MS MARCO, not Amazon product data).
- No external LLM API calls are used.
