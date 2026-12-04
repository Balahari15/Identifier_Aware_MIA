# Identifier-aware membership inference — Poisoned Chalice ICSE 2027
# Quick Starter - smoke test
```bash
bash run_experiment.sh \
  --storage-root "$STORAGE_ROOT" \
  --target-model "$TARGET_MODEL" \
  --general-model "$QWEN_GENERAL" \
  --coder-model "$QWEN_CODER" \
  --dataset-path "$DATASET_PATH" \
  --smoke
```
# Quick Starter - Full Run 
```bash
bash run_experiment.sh \
  --storage-root "$STORAGE_ROOT" \
  --target-model "$TARGET_MODEL" \
  --general-model "$QWEN_GENERAL" \
  --coder-model "$QWEN_CODER" \
  --dataset-path "$DATASET_PATH"
```


## 1. Supply inputs and storage

Use existing, read-only model directories (each containing a complete Hugging Face model/tokenizer snapshot):

| Input | Meaning |
|---|---|
| `--target-model` / `PC_TARGET_MODEL` | The **organiser-provided target** model path; for a Stage 1 smoke test only, provide the original StarCoder2-3B snapshot. |
| `--general-model` / `PC_GENERAL_MODEL` | `Qwen/Qwen2.5-3B`, general-purpose reference snapshot. |
| `--coder-model` / `PC_CODER_MODEL` | `Qwen/Qwen2.5-Coder-3B`, code-specific reference snapshot. |
| `--dataset-path` / `PC_DATASET_PATH` | Dataset root in the layout below, or the Hugging Face dataset repository ID. |
| `--dataset-manifest` / `PC_DATASET_MANIFEST` | Optional explicit JSON mapping from language/split to input files or a saved Dataset directory. |
| `--storage-root` / `PC_STORAGE_ROOT` | Writable directory for caches, features, scores, fitted models, reports and logs. |
| `--hf-cache` / `PC_HF_CACHE` | Optional separate writable Hugging Face cache root. Default: `STORAGE_ROOT/hf_cache`. |
| `--eval-split` / `PC_EVAL_SPLIT` | Default `validation`; use actual organiser-provided evaluation split if different. |
| `--sample-submission` / `PC_SAMPLE_SUBMISSION` | Optional organiser-provided CSV template, to validate keys and output order. |
| `--score-column` / `PC_SCORE_COLUMN` | Score column name for the final export; defaults to `membership_score`. |

All explicit CLI settings take precedence over environment variables and `config.json`. `--target-revision`, `--general-revision`, `--coder-revision`, and `--dataset-revision` support exact Hugging Face commit SHAs. Offline is the default; local directories do not need a Hub revision or network request. For online local development only, `--online` permits Hub requests and revision resolution. A cached Hub identifier in offline mode must use a pinned commit SHA and have all necessary files already cached in `--hf-cache`. The two reference snapshots must be provided separately as the declared auxiliary resources, not downloaded unexpectedly during DelftBlue evaluation.

### Local dataset layout

```
DATA_ROOT/
  Go/train.parquet
  Go/validation.parquet
  Java/train.parquet
  Java/validation.parquet
  Python/train.parquet
  Python/validation.parquet
  Ruby/train.parquet
  Ruby/validation.parquet
  Rust/train.parquet
  Rust/validation.parquet
```


## 2. Run

### Notebook entry point

Open `submission.ipynb` in the extracted directory. Set the paths in the configuration cell (or the `PC_*` environment variables), and run all cells. Set `CREATE_VENV=True` only if a new environment is needed; by default the current interpreter is used. Final execution requires `SMOKE=False` and `ALL_ABLATIONS=False`. The notebook invokes exactly the same `run.py` pipeline as the CLI. Keep the notebook and Python files together when packaging.

### Shell entry point (same algorithm)

Example with **placeholder** paths; replace them with actual input mounts:

```bash
export PC_STORAGE_ROOT=/your/storage/run
export PC_TARGET_MODEL=/your/mounts/target
export PC_GENERAL_MODEL=/your/mounts/qwen2.5-3b
export PC_CODER_MODEL=/your/mounts/qwen2.5-coder-3b
export PC_DATASET_PATH=/your/mounts/dataset
# If using the new venv:
export VENV_DIR=/your/storage/venv
# Optional: preserve previous numeric-library thread count for a reproduction comparison
# export OMP_NUM_THREADS=4  # use --cpu-threads 4 below instead; CLI config sets the count

bash run_experiment.sh --preflight
bash run_experiment.sh --smoke
bash run_experiment.sh
```

## 3. Output layout and cache safety

```
STORAGE_ROOT/
  hf_cache/                    # writable HF hub/dataset cache (unless overridden)
  full/                        # smoke runs use smoke/ instead
    cache/<extraction_signature>/
      config.json
      prepared/                # AST spans, exact target IDs, offsets, metadata
      extracted/{target,general,coder}/
      features/<feature_signature>/
      pca_search_fast_*/       # completed layer-search checkpoints
    runs/<run_id>/
      config_resolved.json
      provenance.json
      features/combined_features.parquet
      models/syntax_length_pca/ # model.pt, preprocessing, epoch and training reports
      reports/                 # parser/recovery, PCA scores/config/models, metrics and telemetry
      submissions/syntax_length_pca.csv
      submission.csv           # selected output, optionally formatted to supplied template
    submissions/syntax_length_pca.csv
    submission.csv             # latest successful run's selected output
    latest_success.json
```




