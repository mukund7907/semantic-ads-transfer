# Semantic Ads Transfer Progress

## Project scope

Use US ESCI judgments to study how semantic relevance transfers to Spain and Japan. The planned teacher will generate pointwise relevance estimates and candidate rankings for distillation into a compact student. ESCI provides relevance judgments. Click and revenue estimates in the later auction replay will come from simulation. See the [project design](01_ESCI_Semantic_Cross_Market_Ads_Ranking.md) for the experiment plan.

## Implemented

The repository has directories for configuration, data processing, notebooks, teacher and student models, evaluation, auction simulation, serving, and reports. The [ESCI processor](data/process_esci.py) accepts the original Amazon examples and product Parquet files or the `DatasetDict` returned by `datasets.load_dataset("tasksource/esci")`.

The processor assembles one slate per locale and query ID. For the Amazon files, it looks up product metadata by locale and product ID. For the Hugging Face dataset, it uses the metadata already attached to each judgment. It collapses whitespace and omits empty product attributes when building product text. The original multilingual query text is retained for inference and evaluation.

| Market | Training pool | Other pool from source training | Test |
| --- | --- | --- | --- |
| US | 70% of eligible query IDs, rounded down | Remaining queries in `validation` | Supplied test queries and judgments |
| ES | 500 eligible query IDs | Remaining queries in `pseudo_train` | Supplied test queries and judgments |
| JP | 500 eligible query IDs | Remaining queries in `pseudo_train` | Supplied test queries and judgments |

### How `SplitRule` works

Each entry under `splits.locales` in [configs/esci.json](configs/esci.json) becomes a `SplitRule`. A rule defines how many eligible query IDs go into labeled `train` and where the remaining eligible queries go. Each query ID counts once and brings its full candidate slate.

1. The processor starts from the source training split. It excludes queries whose ID matches a test query in the same locale or whose normalized text matches a test query in any configured locale. Normalization uses Unicode NFKC, case folding, and whitespace collapsing. The source test slates retain their membership and judgments.
2. Each rule supplies exactly one quota. `train_percent` rounds down, so 70% of 11 eligible US queries gives 7 train and 4 validation queries. `train_queries` requests a fixed count. With 1,240 eligible ES queries and a quota of 500, 500 go to train and 740 go to `pseudo_train`. `remainder` names that second pool. Validation retains labels, and `pseudo_train` omits them.
3. The processor uses the seed to select query groups reproducibly, even if the input row order changes. When two IDs normalize to the same text in the same locale, they go into one pool and count as two IDs toward its quota. The run fails if too few eligible queries remain or if whole groups cannot fill the exact quota.

## Configuration and Colab usage

Edit the JSON config to change paths, input source, dataset release, market quotas, split seed, label gains, serialized product fields, or batch sizes. The order of the entries under `products.fields` determines the order of the lines in `product_text`. The processor uses Python 3.10 or later and `pyarrow`. Hugging Face input also requires `datasets`.

With the repo available in Colab and Drive mounted, pass the `DatasetDict` you already loaded. The processor writes to the configured output directory and requires a new directory for each run.

```python
from data.process_esci import process_hf_esci

manifest = process_hf_esci(esci)  # esci is the loaded DatasetDict
```

For a saved Hugging Face dataset or the configured Hugging Face cache, use `python -m data.process_esci --source tasksource`. For the original Amazon files, use `python -m data.process_esci --source raw`. The CLI accepts `--config` for a different JSON file and `--raw-dir`, `--output-dir`, and `--seed` for one-off overrides. CLI overrides take precedence over the config.

The default output is `/content/drive/MyDrive/llm_expts/datasets/amazon_esci_processed`. The per-market Parquet files contain `locale`, `query_id`, `query`, and `products`. Each labeled candidate has `product_id`, `product_text`, `esci_label`, and `gain`. Candidates in `pseudo_train` contain `product_id` and `product_text` only. `manifest.json` logs the source, run settings, counts by split, training exclusions, and candidate pairs with missing metadata.

## Verification and next milestone

Local fixtures cover both input formats, configured split quotas, reproducible query membership, leakage exclusions, preservation of test candidates and judgments, and omission of labels from `pseudo_train`. The full Colab Drive dataset still needs a run to confirm its actual per-market counts and metadata coverage.

The next milestone in the design is an evaluation harness and a directly supervised multilingual baseline. Once the full dataset is processed, the manifest will provide the counts for those experiments.
