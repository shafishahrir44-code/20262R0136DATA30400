# DATA304 Final Project — Which Product Are These Reviews About?

Match 5 user reviews to the correct product in a 50,000-item catalog (Recall@10).

## Setup
1. Put `catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt` in `data/`.
2. `pip install -r requirements.txt`

## Reproduce
```bash
bash run.sh
```

## Structure
- `src/` — pipeline code
- `llm_logs/` — all GPT-4o mini prompts/outputs (required by the LLM policy)
- `outputs/` — predictions & intermediate files (git-ignored)
