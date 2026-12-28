# Federated Learning When Only a Few Clients Can Run a Large Language Model: An Empirical Study of Bank Transaction Classification

Code and results for a manuscript in preparation.

## Layout

| Path | Content |
|---|---|
| `src/` | data loading, small model and federated training, LLM calls |
| `scripts/` | experiments (`partial.py`, `server_gen.py`, `second_llm.py`, `distill.py`), reports, `verify_*.py` checks, earlier rounds |
| `tests/` | pytest suite |
| `*_PLAN.md`, `PROTOCOL.md` | experiment plans (in Chinese) |
| `results_partial/`, `results_server_gen/`, `results_second_llm/`, `results_distill/` | main experiments: reports, summaries, settings, LLM outputs, judging-run predictions, derived tables |
| `results/`, `results_control/`, `results_d1_confirm/`, `results_v2/` to `results_v4/` | earlier rounds, reports, CSV files and selected settings only |
| `results_real/summary.csv` | aggregate results on the real participant data (per-class recall removed) |
| `paper/` | figure script |

The plans were fixed before the corresponding runs. The only evidence of this is local file hashes and timestamps; they were not registered with any third party. Later changes are listed as deviations in the plans.

## Environment

Python 3.11.9, PyTorch 2.14.1, Transformers 5.27.1, sentence-transformers 6.3.0, NumPy 2.4.6, scikit-learn 1.9.1, on an NVIDIA RTX 3060 (12 GB).

```
pip install -r requirements.txt
```

## Data and models

The synthetic data is the Hugging Face dataset [DoDataThings/us-bank-transaction-categories-v2](https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2) (MIT), revision `3e8d052c`. The tables in `results_partial/tables/` and `results_distill/tables/` are derived from it.

| Model | Revision |
|---|---|
| Qwen/Qwen3-4B | `1cfa9a72` |
| Qwen/Qwen2.5-1.5B-Instruct | `989aa798` |
| microsoft/Phi-4-mini-instruct | `cfbefacb` |
| sentence-transformers/all-MiniLM-L6-v2 | `1110a243` |

`scripts/download.py` downloads the dataset and the models except Phi-4-mini into `data/`. It does not pin revisions. To get the revisions used here, download them explicitly with `HF_HOME=data/hf`:

```
hf download DoDataThings/us-bank-transaction-categories-v2 --repo-type dataset --revision 3e8d052cb7b362fb1a04b6064d2331982553ea56 --local-dir data/d2
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
hf download microsoft/Phi-4-mini-instruct --revision cfbefacb99257ffa30c83adab238a50856ac3083
hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
```

## Method names

| Manuscript | Code |
|---|---|
| Fed-LLM | `FED-S` |
| Local | `LOCAL-S` |
| Ensemble | `ENS-S` |
| Zero-shot Emb | `EMB-ZS` |
| Fed-Semi | `FED-SEMI` |
| Server-Synth | `SYN-CLS` |
| Fuse | `FUSE` |
| Fed-Mix | `FED-MIX` |
| Central | `CEN-S` |
| Supervised-S | `SUP-S` |
| LLM-Reason | `COT128` / `LLM-COT` |
| LLM-Letter | `ZERO` / `LLM-ZERO` |
| Small-LLM | `LLM-SMALL` |

## Reproducing

### Checking the reported numbers (no GPU, no download)

These scripts recompute the decisions from the files in this repository, without importing the experiment code:

```
python scripts/verify_partial.py
python scripts/verify_server_gen.py
python scripts/verify_second_llm.py
python scripts/verify_distill.py
```

`python paper/make_figures.py` draws the figures from the result files.

### Running the experiments

The scripts were run in this order:

```
python scripts/download.py
python scripts/distill.py       && python scripts/distill_report.py
python scripts/partial.py       && python scripts/partial_report.py
python scripts/server_gen.py    && python scripts/server_gen_report.py
python scripts/second_llm.py    && python scripts/second_llm_report.py
```

**Limitation:** a from-scratch rerun from this copy has not been tested. The run scripts are resumable and skip finished cells, so move the shipped results folders elsewhere before a fresh run (later scripts read the tables and predictions of earlier ones).

Earlier rounds (`run.py`, `round*.py`, `control_two_call.py`, `confirm_d1.py`) are included for the record. They need inputs that are not included here, such as caches or other datasets (MoneyVis Open Bank; `00_budgetwise_signal_test.py` also needs code and data from outside this folder).

### Tests

```
python -m pytest -q tests -p no:cacheprovider
```

From this repository alone: 124 passed, 14 failed. Of the failures, 9 need the real-data plan, which is not included, and 5 need the datasets, which are not included.

## Main results

Macro-F1 on the synthetic data (14 classes), 4 of 20 clients able to run the LLM, mean over two test tables. Source: `summary.csv` in the three result folders.

| Method | Qwen3-4B | Phi-4-mini |
|---|---|---|
| Fed-LLM | 0.314 | 0.287 |
| Local | 0.189 | 0.173 |
| Ensemble | 0.239 | 0.221 |
| Fed-Semi | 0.283 | not run |
| Zero-shot Emb | 0.241 | 0.210 |
| Server-Synth | 0.252 | 0.256 |
| Fuse | 0.343 | 0.293 |
| LLM-Reason (LLM labels every test row) | 0.626 | 0.529 |
| Fed-LLM with 20 of 20 clients | 0.454 | 0.406 |

Fed-Semi did not improve on Fed-LLM, and applying the LLM directly to every test row scores far higher than any small model.

Real participant data (one evaluation, Macro-F1 over 8 classes), from `results_real/summary.csv`:

| Method | Qwen3-4B | Phi-4-mini |
|---|---|---|
| Fed-LLM | 0.260 | 0.230 |
| Local | 0.148 | 0.135 |
| Zero-shot Emb | 0.384 | 0.255 |
| Server-Synth | 0.320 | 0.422 |
| Fuse | 0.344 | 0.242 |
| LLM-Reason | 0.530 | 0.463 |
| Majority class | 0.075 | 0.075 |

On the real data Fed-LLM did not keep its synthetic-data advantage: with Qwen3-4B it lost to zero-shot classification (difference -0.124, 95% CI [-0.187, -0.039]), and with Phi-4-mini it lost to the server-generated data (-0.191, 95% CI [-0.267, -0.086]).

## What is not included

- Real participant transactions, and any per-transaction prediction or label derived from them.
- The plan and freeze record of the real-data evaluation.
- Development-set predictions, LLM and embedding caches, logs.
- Model weights and the downloaded dataset.
- The manuscript.

`scripts/real_eval.py`, `real_report.py` and `verify_real.py` are included to show how the real-data numbers were computed. They cannot run without the data.

## Licence

The code is under the MIT licence (`LICENSE`). The derived synthetic tables come from the MIT-licensed dataset by DoDataThings named above. Model outputs stored in the result folders are subject to the licence of the model that produced them.
