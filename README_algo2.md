# Algorithm 2: Attention-Based Multiple-Instance Learning for Study-Level Prediction

**Author:** Rahul Pingali · CS 5100 Foundations of AI, Fall 2026 (Northeastern University)
**Team project:** *Reliable Abnormality Detection in Musculoskeletal Radiographs* (Hardik Joshi, Rahul Pingali, Nikhil Chaganti)

MURA labels whole **studies** (one patient visit, one body part, usually 2–4 X-ray views), not single images. The standard rule classifies each image and averages the probabilities, so an abnormality visible in only one view can be outvoted. Algorithm 2 treats each study as a **bag of views** and replaces averaging with **gated attention pooling** (Ilse et al., 2018), which learns how much each view should count. It is compared against mean and max pooling trained identically, and against Algorithm 1's view-average rule.

> **Algorithm 2 depends on Algorithm 1.** It does not train an image model. It trains a small head on per-image features produced by Algorithm 1's fine-tuned DenseNet-169. You need Algorithm 1's cached features before anything here will run (see [Step 1](#1-get-the-algorithm-1-outputs)).

---

## Results (test set, 1,199 studies; pooling methods: mean ± std over 5 seeds)

| Method | Macro-F1 | Abnormal recall | Abnormal κ | Abnormal AUC | ECE |

| View average (Algorithm 1 rule) | 0.788 | 0.712 | 0.627 | 0.878 | **0.043** |
| Mean pooling | **0.800** ± 0.004 | 0.717 ± 0.028 | 0.633 ± 0.008 | 0.890 ± 0.002 | 0.055 ± 0.010 |
| Max pooling | 0.797 ± 0.005 | **0.726** ± 0.013 | **0.634** ± 0.007 | 0.890 ± 0.002 | 0.055 ± 0.008 |
| **Attention (Algorithm 2)** | 0.799 ± 0.006 | 0.715 ± 0.013 | 0.633 ± 0.012 | **0.891** ± 0.003 | 0.056 ± 0.008 |

**Findings.**
- All study-level pooling methods beat averaging per-image probabilities (≈ +0.01 macro-F1, +0.012 AUC), mostly on studies with **4+ views** (0.816 / 0.805 vs 0.763).
- Learned attention **ties** mean pooling: its weights stay close to uniform (normalized entropy 0.92–0.95).
- The weights are **modestly faithful**: removing the top-weighted view changes P(abnormal) by 0.069 vs 0.049 for a random view, and flips the decision 6.5% vs 5.0% of the time.
- Abnormal **hand** studies remain hard for every method (recall 0.52–0.56).

---

## How Algorithm 2 fits into the project

```
MURA images ──► Algorithm 1 (branch hardik_algo1)
                fine-tune DenseNet-169 (cross-entropy), then extract one
                1,664-d feature vector per image  ──►  data/features/*.npy / *.csv / *.pt

                Algorithm 2 (this branch)
                group images into studies ─► attention / mean / max pooling ─► 14-class study prediction
```

Algorithm 3 (branch `Algorithm3-MCDropout`) uses the same cached features.

---

## 1. Get the Algorithm 1 outputs

Three files from Algorithm 1 are required. They are **not in the repository** (the feature file is 133 MB, over GitHub's 100 MB limit).

| File | Size | What it is |
|---|---|---|
| `features_densenet169_ce.npy` | 133 MB | `float16` array `[40005, 1664]`: one global-average-pooled DenseNet-169 feature vector per image, taken before the classifier |
| `features_densenet169_ce_index.csv` | 5 MB | One row per image, **in the same order** as the `.npy` rows |
| `backbone_densenet169_ce.pt` | 51 MB | Algorithm 1's cross-entropy checkpoint. Only its 14-class classifier layer is used, to compute the view-average baseline |

**Where to get them:** Obtain the necessary 3 files from the **Releases** page on the github. Another option is to regenerate them with Algorithm 1's pipeline on branch `hardik_algo1`: train the cross-entropy model, then extract features for all train/val/test images with the model in `eval()` mode and the same test-time preprocessing.

**Where to put them** (the folder is git-ignored):

```
<repo>/
└── data/
    └── features/
        ├── features_densenet169_ce.npy
        ├── features_densenet169_ce_index.csv
        └── backbone_densenet169_ce.pt
```

**Index CSV columns** (the code relies on these names):

| Column | Example | Meaning |
| `rel_path` | `train/XR_ELBOW/patient00011/study1_negative/image1.png` | Image path |
| `patient` | `patient00011` | Patient ID |
| `study` | `XR_ELBOW/patient00011/study1_negative` | **Study ID, used to group images into bags** |
| `body_part` | `Elbow` | One of 7 regions |
| `abnormal` | `0` / `1` | Study label |
| `joint` | `0`–`13` | 14-class label = `2 × region index + abnormal` (odd = abnormal) |
| `split` | `train` / `val` / `test` | Patient-level split shared by the team |


## 2. Set up the environment

Tested with Python 3.13 on Windows, **CPU only** (no GPU needed: each training run takes about a minute).

```bash
python -m venv .venv
# Windows:  .\.venv\Scripts\Activate.ps1      macOS/Linux:  source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas scikit-learn matplotlib
```

(`pip install -r requirements.txt` from Algorithm 1 also works; install the CPU build of PyTorch first if you have no NVIDIA GPU.)

---

## 3. Run

Run every command **from the repository root** (paths like `data/features/` are relative).

**Step 1: check the data loader** (seconds)

```bash
python src/mil_dataset.py
```

Expected:
```
train: 12106 studies, 4670 abnormal, 9% single-view
val: 1351 studies, 507 abnormal, 7% single-view
test: 1199 studies, 538 abnormal, 8% single-view
batch: (4, M, 1664) | views per study: [...] | labels: [...]
```

**Step 2: check the model** (seconds). This confirms the shapes, that attention weights sum to 1, and that padding gets zero weight.

```bash
python src/attention_mil.py
```

**Step 3: train and evaluate** (about 15–20 min on CPU for 3 methods × 5 seeds × 25 epochs)

```bash
python src/train_mil.py                       # full run, reproduces the table above
python src/train_mil.py --seeds 1 --epochs 3  # quick smoke test (~1 min)
```

| Option | Default | Meaning |
|---|---|---|
| `--poolings` | `attention mean max` | Methods to train |
| `--seeds` | `5` | Seeds per method (0 … n−1) |
| `--epochs` | `25` | Epochs per run; the best validation epoch is kept |
| `--lr` | `1e-3` | Adam learning rate |

**Step 4: analysis and figures** (a few minutes; requires the full Step 3 run, 5 seeds of every method)

```bash
python src/mil_analysis.py
```

---

## 4. Outputs (`results/mil/`, git-ignored)

| File | From | Contents |
|---|---|---|
| `test_results.csv` | train | One row per method × seed: macro-F1, abnormal recall, κ, AUC, ECE, best epoch, validation F1 |
| `test_summary.csv` | train | Mean and std over seeds (the results table) |
| `view_average_test_probs.npy` | train | Algorithm 1 view-average baseline probabilities |
| `{method}_seed{k}_test.pt` | train | Test probabilities and per-study attention weights |
| `{method}_seed{k}_model.pt` | train | Trained model weights |
| `test_studies.csv` | train | Test study metadata (region, number of views, label) |
| `by_views.csv`, `by_region.csv` | analysis | Macro-F1 by number of views; abnormal recall by body region |
| `weight_spread.csv` | analysis | Normalized entropy and top weight of attention (1.0 = uniform) |
| `faithfulness.csv` | analysis | Drop top-weighted vs random view: change in P(abnormal) and flip rate |
| `figs/macro_f1_by_views.png`, `figs/abn_recall_by_region.png` | analysis | Paper figures |

---

## 5. Code map

| File | What it does |
|---|---|
| `src/mil_dataset.py` | Loads the cached features and index; groups images into **study bags** per split; `collate_bags` pads studies to the same length and builds a **mask** (True = real view) |
| `src/attention_mil.py` | `GatedAttentionPool` (tanh branch × sigmoid gate → score → masked softmax → weighted sum), `MeanPool`, `MaxPool`, and `MILModel` = pooling → dropout → linear classifier. Only the pooling differs between methods |
| `src/train_mil.py` | View-average baseline from Algorithm 1's classifier; training with Adam + cross-entropy on study labels; best epoch by validation macro-F1; test scored once; metrics; saves results |
| `src/mil_analysis.py` | Breakdowns by number of views and body region, attention weight spread, faithfulness test, figures |

**Method details.** Frozen 1,664-d features; gated attention with hidden size 128 (`V`, `U` ∈ ℝ^{128×1664}, `w` ∈ ℝ^{128}); padded views masked with −∞ before the softmax; dropout 0.25; linear 1,664 → 14 classifier; Adam (lr 1e-3, weight decay 1e-4), batch 64 studies, 25 epochs; 449,679 parameters (attention) vs 23,310 (mean/max). Abnormal probability = sum of the 7 odd `joint` classes. ECE uses P(abnormal) with 10 equal-width confidence bins.

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: data/features/...` | Run from the repo root, and check the three files are in `data/features/` (Step 1) |
| `AttributeError: 'DataFrame' object has no attribute ...` | The index CSV has different column names than expected. Print `pd.read_csv(...).columns` and compare with the table in Step 1 |
| `Skipping view-average baseline` | `backbone_densenet169_ce.pt` is missing. Training still runs, but `mil_analysis.py` needs the baseline file |
| `mil_analysis.py` cannot find `*_seed4_*` | Run the full `train_mil.py` (5 seeds, all three methods) first |
| PowerShell blocks `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |

---

