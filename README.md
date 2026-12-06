# Knee MRI abnormality detection (BME 383J)

Code for the BME 383J knee MRI abnormality detection project.

## Required inputs and setup

- **Kaggle:** an account that has accepted the competition rules. Steps 0–3 and 8 run in Kaggle notebooks on the default GPU image (pydicom ≥ 3, OpenCV).
- **GPU cluster (steps 4–5):** a CUDA GPU with bfloat16, Python 3.12, PyTorch 2.10, `timm` 1.0.26, NumPy, pandas and scikit-learn. Steps 6, 7 and 9 run on a CPU.
- **Public label datasets on Kaggle:** `pilkwang/rsna-knee-llm-labels`, `stevenleehans/rsna-knee-llm-report-labels` and `riadmohamed42/jev-knee-labels`.

## Layout

| Path | Contents |
|---|---|
| `preprocessing/` | Kaggle notebooks: decoder wheels, labels and folds, image cache |
| `training/` | Frozen-encoder heads, partial fine-tuning and its three run settings (`configs/`) |
| `inference/` | Hotelling templates, checkpoint export, Kaggle inference |
| `evaluation/` | Table 4 intervals and the recorded private-test scores |

## 1. Prepare labels and images on Kaggle

Run these in order. Keep their outputs private (competition rules).

| Step | File | Attach | Produces |
|---|---|---|---|
| 0 | `preprocessing/00_decoder_wheels.py` (once, internet on) | — | `wheels/`: offline JPEG Lossless / JPEG 2000 decoders |
| 1 | `preprocessing/07_labels_folds.ipynb` | competition data, `pilkwang/rsna-knee-llm-labels`, `stevenleehans/rsna-knee-llm-report-labels` | `labels_12.csv`: averaged labels and five report-grouped folds (seed 42) |
| 2 | `preprocessing/11_label_sources.ipynb` | output of step 1, `riadmohamed42/jev-knee-labels` | `labels_12_v2.csv`: adds the training target `jev_hybrid__*`; label check on the 58 development exams |
| 3 | `preprocessing/08_cache.ipynb`, three runs | competition data, output of step 0 | `stacks_p*_s*.npy`, `masks_p*_s*.npy`, `index_p*.csv`: 64-slice, $336\times336$ uint8 stacks |

Step 3 builds one third of the cache per run: set `PART = 1`, `2` and `3` in the line `PART, N_PARTS, SHARD = 1, 3, 256` under *Build*.

Download the outputs into one flat folder. Set `KAGGLE_NOTEBOOK` to your Kaggle username and the notebook's slug, and repeat the download for each notebook:

```bash
export KNEE_ROOT=/path/to/project
KAGGLE_NOTEBOOK="your-kaggle-username/your-notebook-slug"
kaggle kernels output "$KAGGLE_NOTEBOOK" -p "$KNEE_ROOT/data_cache"
```

`$KNEE_ROOT/data_cache/` must hold all three cache parts, `labels_12.csv` and `labels_12_v2.csv`.

## 2. Train and export on the cluster

The first command downloads the three pretrained encoders from Hugging Face. The DINOv3 weights are distributed under Meta's DINOv3 licence, which must accompany them and every checkpoint built from them (the `dinov3s` files below).

```bash
cd bme383j-knee-mri-detection-release
export KNEE_ROOT=/path/to/project HF_HOME=/path/to/hf_cache
python -c "import timm; [timm.create_model(a, pretrained=True) for a in ('resnet18.tv_in1k', 'vit_small_patch14_dinov2.lvd142m', 'vit_small_patch16_dinov3.lvd1689m')]"   # once, online
export HF_HUB_OFFLINE=1

# Step 4: frozen encoder (features + fold-2 heads)
python training/train_frozen.py

# Step 5: partial fine-tuning, one run per encoder
python training/train_partial_finetuning.py --config training/configs/partial_resnet18.json
python training/train_partial_finetuning.py --config training/configs/partial_dinov2s.json
python training/train_partial_finetuning.py --config training/configs/partial_dinov3s.json

# Steps 6, 7, 9: Hotelling templates, Kaggle checkpoints, Table 4 (CPU)
python inference/fit_hotelling.py "$KNEE_ROOT/kaggle_upload" "$KNEE_ROOT/analysis"
python inference/export_checkpoints.py "$KNEE_ROOT/kaggle_upload" "$KNEE_ROOT/analysis/export_report.json"
python evaluation/validation_intervals.py "$KNEE_ROOT/analysis" "$KNEE_ROOT/analysis/table4_validation_intervals.csv"
```

| Step | Writes (under `$KNEE_ROOT`) |
|---|---|
| 4 | `runs/frozen/`: encoder features (`feat_<enc>_224_ref.npy`, `windows_meta.npz`), fold-2 heads (`heads_<enc>_224/head_fold2.pt`) and their fold-2 predictions (`val_predictions_fold2.csv`) |
| 5 | `checkpoints/partial_<enc>_fold2/fold2_final.pt`; `runs/partial_<enc>_fold2/`: run settings, training history, summary and fold-2 predictions (`val_predictions_fold2.csv`) |
| 6 | `kaggle_upload/ho_template_<enc>_fold2.npz`; `analysis/ho_fold2_scores_<enc>.csv` (fold-2 Hotelling scores) |
| 7 | `kaggle_upload/frozen_<enc>_fold2_final.pt` and `partial_<enc>_fold2_final.pt`; `analysis/export_report.json` |
| 9 | `analysis/table4_validation_intervals.csv`: Table 4 of the report |

`kaggle_upload/` then holds the nine files needed on Kaggle (six checkpoints, three templates). `runs/` and `analysis/` hold per-exam predictions and scores; keep them with the data and do not upload them.

## 3. Score the test set on Kaggle (step 8)

1. Upload `kaggle_upload/` as a private Kaggle dataset, with the DINOv3 licence file for the `dinov3s` checkpoints.
2. Create a notebook with a T4 GPU and internet off. Attach the competition data, the step-0 output and that dataset.
3. In the first cell, choose the evaluation:

   ```python
   import os; os.environ.update(KNEE_MODEL="partial", KNEE_ENCODER="dinov3s", KNEE_SMOOTH4="0")
   ```

   Then paste the contents of `inference/kaggle_inference.py` into the next cell.
4. An interactive run scores only the few visible test exams. *Submit* makes Kaggle rerun the notebook on the hidden test set and return the public and private scores.

| Variable | Values |
|---|---|
| `KNEE_MODEL` | `frozen` (frozen-encoder detector), `partial` (partially fine-tuned detector), `hotelling` (Hotelling observer) |
| `KNEE_ENCODER` | `resnet18`, `dinov2s`, `dinov3s` |
| `KNEE_SMOOTH4` | `0` reference images; `1` $4\times4$ block-averaged images (`frozen` and `partial` only) |

Each run writes `submission.csv`, a per-study log `inference_report_test.csv` and `inference_summary.json`. Every study is scored with all valid three-slice groups, as acquired and mirrored; if a run is projected to exceed 7.5 h, the mirrored view is dropped and the per-study log records it. With `KNEE_SMOOTH4=1`, each $336\times336$ slice is block-averaged to $84\times84$ and upsampled back (bicubic) after mirroring and before the resize to $224\times224$, so the detector weights and input size are unchanged.

The private-test scores of the 15 reported configurations are in `evaluation/private_test_scores.csv`.

To run outside Kaggle:
- Set `KNEE_INPUT_ROOT` to a folder that holds the competition data as `rsna-knee-abnormality-detection/`, or set `RSNA_DATA` to the data folder.
- Put the checkpoint folder beside it. Its name must not contain `rsna-knee-abnormality-detection`. Files are searched up to three levels deep, and exactly one checkpoint (and one template) must match.
- Set `KNEE_SKIP_WHEELS=1` if the DICOM decoders are already installed.
