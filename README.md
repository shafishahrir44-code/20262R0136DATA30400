# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of one product, return the top-10 product IDs from a 50,000-item catalog (Recall@10).

## Final pipeline
1. **Candidates**: fine-tuned bi-encoder (Contriever-MSMARCO, InfoNCE with BM25 hard negatives) + BM25, merged with reciprocal rank fusion (top-100). Dense scores are normalized over all test queries (dual softmax) to reduce hub items.
2. **Rerank**: cross-encoder (MiniLM-L6 MS MARCO) fine-tuned with a listwise softmax learning-to-rank loss; its scores are also dual-normalized (strength 0.25) and combined with the dense score: `softmax(reranker) + 1.5 * softmax(dense / tau)`.
3. **Review matching**: test reviews are matched to the reviews of training products with a review-to-review encoder (the bi-encoder further trained with InfoNCE to match two reviews of an instance to its other three, on train and test reviews); review similarities are normalized over all test queries (dual softmax) to reduce hub items; final score = rerank score + `w * softmax(review similarity / tau)`.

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
| `src/train_review_encoder.py` | `checkpoints/review_encoder` |
| `src/predict.py --rev_encoder checkpoints/review_encoder --dual --dual_cand --n_cand 100 --ce_dual 0.25 --dense_w 1.5 --final_w W` | `outputs/ft_dense_d.csv`, `outputs/rerankrdce0.25v1.5.csv`, `outputs/review_onlyrdc.csv`, `outputs/finalrdce0.25v1.5_w*.csv`, `outputs/2024320364_final.csv` |

Trained checkpoints: [checkpoints.zip](https://drive.google.com/file/d/1nza_xWEmqGB-mKWV9OM2JQSSsgBhmVcE/view?usp=sharing). To skip training, unzip it in the project root (creates `checkpoints/biencoder`, `checkpoints/reranker`, `checkpoints/review_encoder`) and run:
```bash
python src/make_split.py && python src/predict.py --rev_encoder checkpoints/review_encoder --dual --dual_cand --n_cand 100 --ce_dual 0.25 --dense_w 1.5 --final_w 0.5
```

## Baselines (results table)
```bash
python src/bm25.py                                              # BM25
python src/bm25.py --exclude_train --out outputs/bm25_excl.csv  # BM25, train items removed
python src/bm25.py --add_reviews --out outputs/bm25_rev.csv     # BM25, train reviews appended
python src/bm25_fusion.py --weights 0.05 0.1 0.2                # BM25 metadata + review index fusion
python src/dense.py                                             # zero-shot dense (Contriever-MSMARCO)
python src/predict.py                                           # fine-tuned dense, rerank, fusion with bi-encoder review matching
python src/predict.py --exclude_train                           # same, train products only via review matching
```

## Notes
- Seeds fixed to 42 (`random`, `numpy`, `torch`, `torch.cuda`).
- Pretrained models: `facebook/contriever-msmarco` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (trained on MS MARCO, not Amazon product data).
- No external LLM API calls are used.
