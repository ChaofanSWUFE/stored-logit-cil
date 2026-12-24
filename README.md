# When Does Matching Stored Logits for Later Classes Help Class-Incremental Learning?

Minimal, standalone code repository for reproducing the controlled experiments and post-training analyses in the *Neurocomputing* manuscript *"When Does Matching Stored Logits for Later Classes Help Class-Incremental Learning?"*.

> **Release scope.** No datasets, pretrained weights, checkpoints, or raw training logs are bundled in this repository. Users download datasets manually and train from scratch to reproduce runs. The `results/` directory bundles **paired evaluation summaries computed from our real training runs** (using `src/analysis/suite_metrics.py` and `src/analysis/offsets.py`) so that reported contrasts, intervals, and per-order paired differences can also be checked without retraining. Third-party replay frameworks (Mammoth, CSReL, ProNC, STAER) are not redistributed here; the exact upstream revisions, single-point modifications, and hyperparameters used in our comparisons are documented in [Public Replay Implementations](#public-replay-implementations) below.

---

## Summary of the Three Conditions

Stored-logit replay caches each buffered example's full logit vector `z` together with a binary storage mask `S` indicating classes already seen at storage. When replayed later, the coordinates partition into:

- **`S` (`seen_at_storage`)**: classes seen when the example entered memory.
- **`N` (later-learned classes)**: classes learned after storage up to the current stage.
- **`F` (still-unseen classes)**: classes with no positive examples yet at replay time.

Keeping normalization (`full`, denominator `B * C`) and nominal weight (`beta`) fixed, our interventions show that whether matching `N` helps depends on three conditions:

1. **Training pipeline** (sign before correction): e.g., on ImageNet-100, adding `N` (`U - (S U F)`) raises ResNet-18 FAA but lowers ViT-Tiny FAA as task prediction moves in opposite directions.
2. **Post-training calibration data**: per-task additive offsets fitted on held-out images reverse the ranking in favor of deletion in both pipelines; offsets fitted on the final replay buffer leave a large masking cost in CSReL compared with matched non-buffer images with identical class counts.
3. **Prediction path**: the effect reaches predictions whenever they read a linear head constrained by frozen stored logits, weakens when targets are refreshed, and vanishes behind fixed prototypes in ProNC.

---

## Repository Structure

```text
.
├── pyproject.toml
├── configs/
│   ├── class_orders/           # 42 frozen class-order JSONs (20 main CIFAR/IN-100, 12 transfer, 10 text)
│   └── examples/               # 7 ready-to-run representative YAML configs
├── src/
│   ├── config.py               # Defaults and strict YAML schema validation
│   ├── datasets.py             # Benchmark factory for the 6 controlled vision datasets
│   ├── models.py               # ResNet-18, ViT-Tiny/DeiT-Tiny, and ViT-B/16 builders
│   ├── losses.py               # Support masks, MSE/KL distillation, seen-CE, norm matching
│   ├── buffer.py               # Deterministic reservoir replay buffer with S masks
│   ├── probe.py                # Task-3 residual and gradient-norm component probe
│   ├── metrics.py              # Trajectory metrics (Eq. 4) and 4-outcome decomposition (Eq. 5)
│   ├── train.py                # Controlled vision training runner
│   ├── export_logits.py        # Final-checkpoint logit exporter for ImageNet-100 offsets
│   ├── generate_configs.py     # Declarative YAML generator for all main-text vision suites
│   ├── analysis/
│   │   ├── stats.py            # Paired Student-t CIs, exact sign-flip test, Holm adjustment
│   │   ├── suite_metrics.py    # Paired contrast analysis from metrics.jsonl
│   │   └── offsets.py          # Per-task/last-task offsets (Eq. 6), Table 6 probes, source comparison
│   ├── text_cl/
│   │   ├── train_text.py       # Standalone CLINC150 / Banking77 runner
│   │   └── analyze_text.py     # Paired 5-order text analysis
│   └── data_prep/
│       ├── prepare_imagenet100.py      # Extract ImageNet-100 from ILSVRC2012 tar archives
│       └── prepare_stanford_cars.py    # Export Stanford Cars parquet mirror to ImageFolder
├── scripts/
│   ├── run_vision_suite.sh
│   ├── run_offsets_pipeline.sh
│   ├── run_text_suite.sh
│   └── verify_smoke.sh
├── results/                    # Paired evaluation summaries computed from real runs
│   ├── vision_suites_paired_summary.json
│   └── imagenet100_offsets_summary.json
└── tests/                      # Unit and synthetic end-to-end smoke tests (CPU, offline)
```

---

## Installation

Python 3.10 or 3.11 is required. Using [`uv`](https://docs.astral.sh/uv/) or `pip`:

```bash
# Core vision experiments + offset analysis
pip install -e ".[dev]"

# Optional: text classification experiments (CLINC150, Banking77)
pip install -e ".[text]"

# Optional: Stanford Cars preparation helper
pip install -e ".[prep]"
```

Verify the installation without downloading any datasets:

```bash
bash scripts/verify_smoke.sh
```

Pretrained vision and text backbones are loaded automatically from official `torchvision`, `timm`, and HuggingFace tags on first use:
- ResNet-18: `torchvision.models.ResNet18_Weights.IMAGENET1K_V1`
- ViT-Tiny (AugReg IN-21K+1K): `vit_tiny_patch16_224.augreg_in21k_ft_in1k`
- DeiT-Tiny (IN-1K control): `deit_tiny_patch16_224.fb_in1k`
- ViT-Tiny (AugReg IN-21K-only control): `vit_tiny_patch16_224.augreg_in21k`
- ViT-B/16 (AugReg IN-21K slow learner): `vit_base_patch16_224.augreg_in21k`
- Text encoders: `bert-base-uncased`, `roberta-base`

---

## Dataset Preparation

Place datasets under `data/` (or set `export DATASET_ROOT=/path/to/data` / override `--dataset-root`).

### Vision Benchmarks

| Dataset | Config `dataset_root` | Expected Layout |
|---|---|---|
| CIFAR-100 | `data` | `data/cifar-100-python/` (downloaded automatically by torchvision/Avalanche if missing) |
| ImageNet-100 | `data/imagenet-100` | `data/imagenet-100/imagenet/{train,val}/<wnid>/*.JPEG` + `imagenet100_wnid_to_global_idx.json` |
| CUB-200 | `data/cub200` | `data/cub200/CUB_200_2011/{images/,images.txt,train_test_split.txt}` |
| ImageNet-R | `data/imagenet-r` | `data/imagenet-r/<wnid>/*` (80/20 stratified split generated deterministically with `dataset_split_seed=0`) |
| ImageNet-A | `data/imagenet-a` | `data/imagenet-a/<wnid>/*` (80/20 stratified split generated deterministically with `dataset_split_seed=0`) |
| Stanford Cars | `data/stanford-cars` | `data/stanford-cars/{train,test}/<class_id>/*.jpg` |

Helper scripts for ImageNet-100 and Stanford Cars:

```bash
# Build ImageNet-100 from official ILSVRC2012 tar archives
python -m src.data_prep.prepare_imagenet100 \
  --source-root /path/to/ilsvrc2012_tars \
  --output-root data/imagenet-100

# Export Stanford Cars (official 8,144 / 8,041 split)
python -m src.data_prep.prepare_stanford_cars data/stanford-cars
```

### Text Benchmarks

Provide a directory containing `train.parquet`, `test.parquet` (columns `text` and `intent`), and `intent_names.json` (list mapping integer IDs to intent names; the out-of-scope class `oos` is excluded automatically):
- **CLINC150** (`--dataset clinc`): 150 classes (15 tasks x 10), 15,000 train / 4,500 test examples, buffer 750.
- **Banking77** (`--dataset banking77`): 77 classes (7 tasks x 11), 10,003 train / 3,080 test examples, buffer 385.

---

## Quick Start

Run any of the ready-to-use example configurations in `configs/examples/`:

```bash
# CUB-200 ResNet-18 paired U vs M (Table 8, Order 1, seed 1734592778)
python -m src.train --config configs/examples/cub200_rn18_u.yaml
python -m src.train --config configs/examples/cub200_rn18_m.yaml

# CIFAR-100 ViT-Tiny Task-3 component probe (Figure 3, seed 424245)
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python -m src.train --config configs/examples/cifar100_vit_probe_m.yaml
```

Each run writes its outputs to `outputs/runs/<run_id>/`:
- `config_resolved.yaml`: validated config used for the run
- `metrics.jsonl`: per-task `aia`, `af`, `current_task_accuracy`, `old_task_accuracy_mean`, `seen_class_accuracy`, `within_task_accuracy` (`W`), `task_prediction_accuracy` (`T_pred`), `oracle_gap` (`G`)
- `summary.csv`: final run-level summary metrics
- `replay_composition.jsonl`: buffer occupancy and class fractions per task
- `norm_match.jsonl` / `component_probe.jsonl` / `checkpoint.pt`: written when enabled

---

## Reproducing Main-Text Experiments

| Paper Location | Experiment Suite | Config Generator / Script | Analysis Command |
|---|---|---|---|
| Fig. 2a-b, Tables S3, S5-S6 | CIFAR-100 component study (5 orders x 3 seeds x 2 pipelines x 7 arms) | `bash scripts/run_vision_suite.sh cifar100_component` | `python -m src.analysis.suite_metrics --configs-dir configs/generated/cifar100_component` |
| Fig. 2c-d, Table S4 | ImageNet-100 support replication (3 orders x 3 seeds x 2 pipelines x 2 arms) | `bash scripts/run_vision_suite.sh imagenet100_support` | `python -m src.analysis.suite_metrics --configs-dir configs/generated/imagenet100_support` |
| Sec. 5.2, Table S7 (Static weight) | Static masked loss amplification (`beta in {2, 8, 32}`, 3 pairs, with self-contained `U`/`M` controls: 30 configs) | `bash scripts/run_vision_suite.sh static_beta` | `python -m src.analysis.suite_metrics --configs-dir configs/generated/static_beta` |
| Table 2 | Same-state gradient-norm matching (`NM - U`, 7 pairs) | `bash scripts/run_vision_suite.sh imagenet100_normmatch` | `python -m src.analysis.suite_metrics --configs-dir configs/generated/imagenet100_normmatch` |
| Fig. 3, Table S10 | Task-3 local residual & gradient-norm probe (4 trajectories) | `bash scripts/run_vision_suite.sh component_probe` | Read `outputs/runs/probe_*/component_probe.jsonl` |
| Tables 3-4, Fig. 1b, Table S11 | Four-arm attribution (`U`, `M`, `S U N`, `S U F`) & 4-outcome decomposition | `bash scripts/run_vision_suite.sh four_arm` | `python -m src.analysis.suite_metrics --configs-dir configs/generated/four_arm` |
| Fig. 4, Tables 5-6, Fig. 1c, Tables S13, S23 | ImageNet-100 held-out per-task offsets (orders 8-12, `U`, `M`, `S U F`), shared-subset/partition probes, 100-image resampling (Panel A of S23), and linear task-order controls (Panel B of S23) | `bash scripts/run_offsets_pipeline.sh` | `python -m src.analysis.offsets --runs-dir outputs/runs --include-probes` |
| Table 8, Sec. 5.6, Tables S15-S17 | KL distillation (`klu`, `klm`, plus CIFAR `klsn` and `klm_nm`), seen-class CE, slow learner, ViT-B/16, checkpoint controls, and transfer benchmarks (248 configs) | `bash scripts/run_vision_suite.sh recipes_transfer` | `python -m src.analysis.suite_metrics --configs-dir configs/generated/recipes_transfer` |
| Table 3, Sec. 5.6 | Text classification (CLINC150 4-arm BERT, CLINC150 RoBERTa, Banking77 BERT) | `bash scripts/run_text_suite.sh <clinc_dir> <banking_dir>` | `python -m src.text_cl.analyze_text --results-dir outputs/text/clinc_bert --dataset clinc --model bert-base-uncased --arms u m sn sf` (RoBERTa and Banking77 commands are run automatically by `run_text_suite.sh`) |

To inspect all generated YAML configs without launching training:

```bash
python -m src.generate_configs --suite all --out-dir configs/generated
```

Notes on analysis output:

- `src.analysis.suite_metrics` keys contrasts as `<suite>|<dataset>|<pipeline>|<treat>-<ctrl>` so suites in the same generated directory never overwrite one another (for example, `seen_ce|cifar100|rn|m-u` vs. `slow_learner|cifar100|rn|m-u`).
- Contrast labels give the exact subtraction order `treat - ctrl`. For example, `u-sn` is `U - (S∪N)` and `u-sf` is `U - (S∪F)` (matching main-text Table 4); supplementary tables that list `(S∪N)-U` or `(S∪F)-U` report the negated sign with identical magnitude and interval endpoints swapped. Some supplementary tables use `sn-u` / `sf-u` naming, which equals `-mean` of `u-sn` / `u-sf` (`n_pos` and `n_neg` swap).
- Within each class order, seed pairs are averaged before computing cross-order summaries (`n` equals the number of complete class orders). Orders with any missing run (`metrics.jsonl` absent) are **excluded rather than averaged over partial seeds**: excluded orders and missing run IDs are listed under `coverage` in the JSON report and flagged with a terminal `WARNING`. For offset analyses, missing `final_logits.npz` files are listed under `coverage.missing_run_dirs` and incomplete arm pairs are excluded with a terminal warning. Text analysis (`src.text_cl.analyze_text`) raises `FileNotFoundError` on any missing run output.
- Main-text Table 2 pairs `NM` with the unmasked reference controls from the norm-matching suite (`NM-U` = `-41.10` pp on ResNet-18 and `-31.83` pp on ViT-Tiny when evaluated on the corresponding runs). Supplementary Table S7 additionally reports pairing ViT `NM` with the unmasked controls run on the same GPU as the unamplified masked runs (`-31.98` pp; cross-GPU reference difference `0.16` pp, see Supplementary Section S1); `static_beta` uses self-contained unmasked controls run on your own hardware.
- `recipes_transfer` outputs `m-u` under separate suite prefixes (`seen_ce|...`, `slow_learner|...`, `checkpoint_controls|...`, `transfer|...`) and KL contrasts under `kl|...` (`klm-klu`, `klsn-klu`, `klsn-klm`, `klm_nm-klm`, `klm_nm-klu`).

## Bundled Paired Evaluation Summaries (`results/`)

Two files provide paired summaries computed directly from our completed real training runs (`metrics.jsonl` and exported `final_logits.npz`) using the functions in this repository:

- `results/vision_suites_paired_summary.json`: output of `analyze_suite` for the `cifar100_component`, `imagenet100_support`, `imagenet100_normmatch`, `four_arm`, `static_beta`, and `recipes_transfer` suites, covering Table 2, Table 4, Table 8, Fig. 2a-d, and Tables S3, S4, S7 (static-weight rows), S11, S15–S17. (Fig. 2a-b uses the `acquisition`, `af`, and `faa` means of `mf_b10-u_b10` and `mf_b50-u_b50`, and Fig. 2c-d uses `mf_b50-u_b50` from `imagenet100_support`.)
- `results/imagenet100_offsets_summary.json`: output of `analyze_offset_suite(..., include_probes=True)`, covering Table 5 (`contrasts`), Table 6 (`shared_probe` and `partition_probe`), Table S13 (`shared_probe`), and Table S23 (`small_sample_resampling` and `linear_order_control`, using fixed seed `20261223`).

In both files, each `paired_summary` entry includes `mean`, `ci95`, `n`, `n_pos`, and `values` (the per-order paired differences in percentage points). You can therefore verify the Student-t intervals, positive counts, and exact sign-flip p-values offline without retraining. Values in `results/` come from historical runs on the authors' GPUs; retraining from scratch reproduces the same protocol but individual run accuracies can differ slightly because of GPU architecture and cuDNN/AMP non-determinism (see Cross-hardware variance below), and shared baseline arms across suites may come from different batches (as documented in Supplementary Section S1).

---

## Public Replay Implementations

For external comparison suites (Tables 3, 7, 9, 10, 11; Figure 5), we run the original authors' public repositories unmodified except for restricting the coordinates entering the stored-logit loss while preserving original denominators, optimizers, schedules, and hyperparameters. No third-party source code is bundled here.

| Codebase | Upstream Commit | Methods / Datasets | Single-Point Modification | Key Hyperparameters |
|---|---|---|---|---|
| **Mammoth** (`aimagelab/mammoth`) | `e75a491` | DER++, DER++ + LiDER, DER++ + STAR, X-DER-RPC, X-DER-RPC + STAR on Split CIFAR-100 (10 x 10, 5 seeds) | Multiply the per-coordinate stored-logit regression term by storage mask `S` (keeping denominator fixed). For X-DER-RPC target policy comparison (Table 10), additionally disable future-class target updates (`frozen`). | ResNet-18 (scratch), 50 ep., mem 500, SGD lr 0.03; DER++ (bs 32, alpha 0.3, beta 0.5); LiDER (bs 64, alpha 0.3, beta 0.3); DER++ + STAR (bs 32, alpha 0.4, beta 0.2); X-DER-RPC (+STAR) (bs 32, alpha 0.1, beta 0.5). |
| **CSReL** (author release) | `4257b4e` | CSReL-DER++ on CIFAR-100 (mem 500/200, beta 0.1/0.2) and Tiny-ImageNet (mem 200, beta 0.1), 44 models total | Restrict only the training-time replay MSE support (`S`, `S U N`, or `S U F`) with fixed denominator; coreset selection scoring is unchanged. Save final checkpoint and buffer for offset source analysis via `src.analysis.offsets.compare_calibration_sources`. | ResNet-18 (scratch), no LODE, bs 32, SGD; CIFAR-100 (50 ep., lr 0.02, CE 1.0, logit 0.1/0.2); Tiny-ImageNet (100 ep., lr 0.03, CE 1.0, logit 0.1). |
| **ProNC** (author release) | `b593fe6` | ProNC-DER++ on Split CIFAR-100 (10 x 10, 5 seeds) | Restrict the logit-matching loss to `S` while leaving teacher target recomputation and feature distillation (weight 170) intact. Attach an eval-mode probe at each task boundary scoring both the linear head and fixed ETF prototypes while saving/restoring Python, NumPy, and PyTorch RNG states. | ResNet-18 (scratch), 50 ep., bs 32, SGD lr 0.03, mem 500, logit weight 0.1, feature distillation weight 170. |
| **STAER** (author release) | `2eb2aff` | STAER on Split CIFAR-10 (5 x 2, 4 seeds) | Restrict the Soft-DTW temporal output alignment to classes seen at storage `S`. | SResNet-19 (scratch), 50 ep., 2 time steps, mem 500, author default config. |

For exact reproduction of the CSReL calibration-source comparison (Section 5.5, Table 7, Figure 5), use `fit_per_task_offsets` and `compare_calibration_sources` in `src/analysis/offsets.py`, passing each model's final replay buffer logits/labels and class-count-matched non-buffer training logits/labels (averaged over 20 draws per seed).

---

## Reproducibility Notes

- **Frozen class sequences (`configs/class_orders/`)**: all 42 JSON files are plain index arrays readable without any dataset download:
  - `cifar100_order1.json`–`order5.json` and `imagenet100_support_order1.json`–`order3.json`, `imagenet100_pair_order1.json`–`order7.json`, `imagenet100_offset_order8.json`–`order12.json` list global dataset class IDs in arrival order (for ImageNet-100 these are the 100 global ILSVRC2012 indices listed in `src/datasets.py`, remapped by Avalanche to contiguous labels `0..99`).
  - `transfer_{cub,inr,cars,ina}_order{1,2,3}.json` list the 12 full class sequences (0-indexed source labels) for the transfer benchmarks, matching `class_order_seed` in the generated configs (`random.Random(class_order_seed).shuffle`).
  - `text_clinc_seed{0..4}.json` (150 original integer intent IDs; `oos` intent index 42 excluded) and `text_banking77_seed{0..4}.json` (original integer label IDs `0..76`) list the 10 full class sequences for the text suites, matching `np.random.RandomState(seed).permutation(kept_classes)` in `src/text_cl/train_text.py`.
- **Mixed precision boundary**: Following the paper, the current-task forward pass uses `torch.amp.autocast("cuda")` when `train.use_amp: true`, while both cross-entropy losses and the entire replay forward pass and distillation loss run in FP32. Cached replay logits are always stored on CPU in FP32.
- **Cross-hardware variance**: Multi-epoch AMP/cuDNN runs on different GPU architectures can exhibit small trajectory fluctuations (~0.2-1.5 pp on single runs), while paired contrasts and signs remain consistent.
- **Determinism for local probes**: `component_probe` configs set `deterministic: true`; on CUDA this requires `CUBLAS_WORKSPACE_CONFIG=:4096:8` (set automatically in `src/train.py` and `scripts/run_vision_suite.sh`).
- **Evaluation metrics**: `FAA` (`aia` at the final task) is the unweighted mean of per-task accuracies over all `T` tasks; `within_task_accuracy` (`W`), `task_prediction_accuracy` (`T_pred`), and `oracle_gap` (`G = W - A`) are sample-weighted across seen tasks.

---

## Citation

If you use this code, please cite the accompanying manuscript:

```bibtex
@article{pan2026matching,
  title   = {When Does Matching Stored Logits for Later Classes Help Class-Incremental Learning?},
  author  = {Pan, Chaofan and Li, Yonghao and Yang, Xin},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Submitted}
}
```
