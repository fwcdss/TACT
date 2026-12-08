# TACT

> **Temporal Anticoagulation Clinical Transformer: longitudinal modeling of next-visit warfarin dose and INR**

Reference implementation of **TACT**, a deep learning pipeline that predicts **warfarin dose adjustments** and **follow-up INR** from per-patient clinical time series, in a real-world hospitalized anticoagulation cohort.

---

## Overview

**TACT** (Temporal Anticoagulation Clinical Transformer) models each patient's anticoagulation trajectory as a sequence of clinical events — laboratory results, past warfarin doses, and ward context — and predicts the next clinical decision.

The repository provides two complementary tasks that share the same backbone and data pipeline:

- **Dose classification** — predict the next warfarin dose category (including *stop order*) from the preceding visits.
- **INR regression** — predict the next international normalized ratio (INR) value from the preceding visits.

Both models operate on **irregular, variable-length patient histories** rather than fixed-size feature vectors. A causal Transformer encoder captures temporal dependencies across visits, while static patient-level features are injected through a parallel dense branch.

## Highlights

- Per-patient sequence modeling with a causal Transformer encoder
- Hybrid representation: time-series branch + static/dense feature branch
- Variable-length histories via padding, masking, and sequence unpadding
- Clinical feature engineering for INR target range, INR trend, ward category, and dose change
- Two task heads: multi-class dose prediction and continuous INR regression
- Multi-seed training (5 seeds) with early stopping and mean ± per-seed reporting
- Pretrained scaler support for leakage-free inference
- Config-driven experiments (YAML), including grid-search utilities

## Method

### Framework

```text
Per-patient visit sequence (variable length)
        │
        ├── Time-series features ──► Linear + positional embedding ──► Causal Transformer encoder (2 layers)
        │                                                                          │
        └── Static/dense features ──► MLP projection ──► broadcast over time ──────┤
                                                                                   ▼
                                                                        Concatenate + output layer
                                                                                   │
                                              ┌────────────────────────────────────┴────────────────────────────┐
                                              ▼                                                                 ▼
                              Dose head: per-visit class logits                     INR head: per-visit scalar
                              (CrossEntropyLoss)                                     (L1Loss)
```

### Input representation

Each sample is one patient (`hisidb`) with visits ordered by `execute_time_date`. Every visit contains:

- **Time-series features** (`columns_rnn`): laboratory values such as ALT, AST, BUN, total protein, albumin, hemoglobin, creatinine, D-dimer, PT, TT, platelet count, fibrinogen, and INR (`5211`), plus engineered features.
- **Static/dense features** (`columns_dense`): patient-level context taken from the first visit.

Engineered features include:

| Feature | Description |
|---|---|
| `trend` | INR direction vs. previous visit: stable / rising / falling |
| `gap_lower`, `gap_upper` | Distance of INR from the target window (1.8–2.5) |
| `ward` | Binary indicator for target cardiac surgery wards |
| `diff_dosage` | Warfarin dose change vs. the previous visit |
| shifted columns | Previous-visit values of selected features (`.shift(1)`) |

For the **INR task**, the label is shifted by one visit (`shift(-1)`) so that features from visit *t* predict INR at visit *t+1*; incomplete final rows are dropped.

### Models

| Component | Dose model | INR model |
|---|---|---|
| Entry point | `src/run/main_base_paper.py` | `src/run/main_base_inr_paper.py` |
| Model class | `CausalTransformerBase` | `CausalTransformerInrBase` |
| Label | `drug_dosage` (mapped to classes) | `5211` (continuous INR) |
| Output size | number of dose classes | `1` |
| Loss | `CrossEntropyLoss` | `L1Loss` |
| Batch size | 128 | 32 |
| `d_model` / `proj_size` | 64 / 32 | 128 / 64 |

Shared design:

- `DataEmbedding`: linear projection + sinusoidal positional encoding
- `Encoder`: 2 `EncoderLayer`s with masked `FullAttention` (causal), pre-norm, feed-forward `dim_feedforward=128`
- Padding is removed with `unpad_sequence` before loss computation, so padded timesteps never contribute
- Checkpoints are saved per seed and the best checkpoint is selected on evaluation loss

### Training

- Optimizer: Adam, `learning_rate = 5e-4`
- Up to 100 epochs, early stopping with patience 3
- Evaluation and checkpointing every epoch
- Seeds: `[4, 5, 6, 7, 8]`; metrics are aggregated across seeds
- Optional linear warmup (`warmup_ratio`) and gradient accumulation
- TensorBoard logs and text logs under `logs/`

### Evaluation

Dose predictions are mapped back from class indices to mg values before scoring:

| Metric | Meaning |
|---|---|
| `f1_stop` | F1 for predicting a stop order (dose = 0) |
| `sensitivity_stop` | Recall for stop orders |
| `specificity_stop` | Recall for non-stop orders |
| `acc_0` | Exact dose match (non-zero doses) |
| `acc_1` | Match within ±0.75 mg |
| `acc_2` | Match within ±1.5 mg |
| `acc_20` | Match within ±20% of the true dose |
| `mae` / `mse` / `rmse` | Dose error in mg (non-zero doses) |

The INR model reports `mae` and `mse` in INR units.

## Repository Structure

```text
warfarin_dosage_prediction/              # TACT reference implementation
├── config/
│   ├── wdp_base_config_paper.yaml       # Dose classification configuration
│   └── wdp_inr_base_config_paper.yaml   # INR regression configuration
├── data/
│   └── processed/                       # Preprocessed pickled DataFrames (not included)
├── layers/                              # Embedding, masking, attention, encoder layers
│   ├── embed.py
│   ├── masking.py
│   ├── self_attention_family.py
│   └── transformer_enc_dec.py
├── losses/                              # Reusable loss functions
│   ├── cl_loss.py                       # InfoNCE / multi-modal / supervised contrastive
│   ├── focal_loss.py                    # Focal and weighted BCE variants
│   └── vgae_loss.py
├── models/
│   ├── transformer_base.py              # Dose classification model
│   └── transformer_inr_base.py          # INR regression model
├── references/                          # Column definitions and label maps (not included)
├── src/
│   ├── dataloader/                      # Dataset construction and collate functions
│   ├── feature_engine/                  # Feature scaling / encoding wrappers
│   ├── run/                             # Training entry points
│   ├── shell/                           # Convenience launch scripts
│   ├── trainer/                         # Training, evaluation, checkpointing
│   └── utils/                           # Config, logging, metrics, data processors
├── requirements.txt
└── README.md
```

## Installation

### Create a Python environment

The launch scripts assume Python 3.8; Python 3.9–3.10 should also work.

```bash
conda create -n tact python=3.8
conda activate tact
```

### Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` pins a CUDA 11.8 stack (`torch==2.0.1+cu118`, `torchvision`, `torchaudio`). For CPU-only or different CUDA versions, install the matching PyTorch build first, then the remaining packages.

## Dataset

The pipeline expects three pickled `pandas.DataFrame` splits (`train`, `eval`, `test`), each containing one row per **patient visit** with:

- a patient identifier (`hisidb`),
- a visit timestamp (`execute_time_date`),
- clinical and medication features,
- the task label (`drug_dosage` or `5211`).

Paths and column definitions are declared in the YAML configuration:

- `references/columns/` — continuous / discrete / binary columns
- `references/columns_model/` — time-series (`columns_rnn`) and static (`columns_dense`) columns
- `references/columns_to_delete.txt`, `columns_to_shift.txt`, `columns_new_med.txt`
- `references/setting.py` — dose class mapping (`LABEL_MAP`)

> These reference files are institution-specific and are **not included** in this repository. They must be provided before running the code. Because the underlying data are derived from electronic health records, the raw clinical dataset is **not publicly released**; the code is released so that the pipeline can be adapted to institutionally approved data.

## Run TACT

Experiments are driven by the YAML files. Set the execution mode in the `switch` block:

```yaml
switch:
  do_train: True
  do_eval: True
  do_predict: True
```

- `do_train: False` with `do_predict: True` loads `pretrained_model_path` and only runs inference.
- `do_eval: True` requires `do_train: True`.
- In test-only mode, only the first seed in `seed` is used.

### Dose classification

```bash
bash src/shell/run_base_paper.sh
```

or directly:

```bash
python src/run/main_base_paper.py \
  --yaml_config_path config/wdp_base_config_paper.yaml
```

### INR regression

```bash
bash src/shell/run_base_inr_paper.sh
```

or directly:

```bash
python src/run/main_base_inr_paper.py \
  --yaml_config_path config/wdp_inr_base_config_paper.yaml
```

Override the interpreter if needed:

```bash
PYTHON=/path/to/python bash src/shell/run_base_paper.sh
```

Each run performs:

1. loading and per-patient chronological sorting,
2. label construction and feature engineering (including previous-visit shifting),
3. standardization fitted on the training split (or loaded from a pretrained scaler),
4. training with per-epoch evaluation and early stopping,
5. prediction on train / eval / test,
6. per-seed result pickles plus aggregated logs.

### Outputs

| Path | Content |
|---|---|
| `outputs/models/` | Per-seed checkpoints (`checkpoint-seed{seed}-{step}`) |
| `outputs/tmp/new/` | Per-seed prediction results (`.pkl`) |
| `logs/` | Training logs, TensorBoard events, aggregated metrics |

### Grid search

Both entry points expose `main_grid_search(parameters)`. Uncomment the block at the bottom of the script and provide a parameter grid, e.g.:

```python
parameters = {
    'model_params,transformer,d_model': [64, 128],
    'model_params,transformer,num_layers': [2, 3],
}
main_grid_search(parameters)
```

## Core Technical Contributions

| Challenge | TACT Solution |
|---|---|
| Irregular visit intervals | Per-patient chronological sequences + causal attention |
| Variable-length histories | Padding, causal masking, `unpad_sequence` |
| Mixed feature types | Separate time-series and dense branches, fused before output |
| Clinical context | INR target gaps, INR trend, ward indicator, dose change |
| Distribution differences across splits | Scalers fitted on train only; pretrained scaler reuse |
| Noisy real-world labels | Dose tolerance metrics, stop-order metrics, multi-seed averaging |

## Reproducibility

General workflow:

1. Build the processed train/eval/test pickles.
2. Populate `references/` with column lists and the dose label map.
3. Fit and save the feature scaler on the training split.
4. Train both tasks over the configured seeds.
5. Report mean and per-seed metrics on the held-out test split.

To keep inference leakage-free, set `use_pretrained_scaler: True` and point `pretrained_scaler_path` to the scaler directory saved during training.

## Citation

If you find this repository useful, please cite the accompanying work.

```bibtex
@misc{tact2026,
  title={Temporal Anticoagulation Clinical Transformer: longitudinal modeling of warfarin dose and INR},
  author={Author(s)},
  year={2026},
  note={Manuscript under review}
}
```

> The citation will be updated with the official publication details after acceptance.

## Code Availability

This repository contains the reference implementation of the TACT pipeline. Licensing terms will be specified upon official release of the project.

## Contact

For questions regarding the method or implementation, please open an Issue or contact the corresponding authors.
