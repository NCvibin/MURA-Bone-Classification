# Algorithm 3: MC Dropout Uncertainty with Expected-Utility Referral

Part of the CS 5100 project *Reliable Abnormality Detection in Musculoskeletal Radiographs* on the [MURA](https://stanfordmlgroup.github.io/competitions/mura/) dataset. This branch (`Algorithm3-MCDropout`) contains Algorithm 3. Algorithms 1 and 2 live on their own branches and share the same backbone, splits and 14-class labels.

## What it does

A classifier that always answers errs silently on ambiguous studies. Algorithm 3 decides, for each X-ray **study**, whether to let the model call it normal or abnormal, or to **refer** it to a radiologist, whichever has the lower expected cost.

1. **MC dropout.** A small dropout head on cached DenseNet-169 features is run with dropout left on for 30 passes (one dropout mask per study and pass). The mean of the passes is the abnormal probability; the entropy and the mutual information of the passes measure uncertainty.
2. **Expected-utility referral.** With costs for a false alarm, a miss and a referral, and an assumed radiologist error rate (sensitivity 0.90, specificity 0.95), the policy takes the cheapest of *call normal*, *call abnormal* and *refer*.
3. **Deep ensemble (optional extension).** Five independently trained heads give a second set of samples that plug into the same policy.

Compared against: never refer, always refer, random referral, and thresholding softmax confidence, MC-dropout entropy and MC-dropout mutual information at the same referral rate.

## Main results (test set, 1,199 studies)

All intervals are 95% patient-level bootstrap intervals; the notebook reports them for every number.

| Method | Macro-F1 (14-class) | Abnormal AUC | ECE (14-class) | Cost vs. never referring, ratio 10 |
|---|---|---|---|---|
| Softmax baseline (Algorithm 1 head) | 0.788 | 0.878 | 0.051 | 0.97 [0.87, 1.10] |
| **MC dropout (T = 30)** | 0.801 | 0.893 | 0.026 | **0.90 [0.83, 0.99]** |
| Deep ensemble (M = 5) | 0.799 | 0.894 | 0.031 | 0.94 [0.87, 1.03] |

At a miss-to-false-alarm cost ratio of 10 and referral cost 0.5, MC dropout with the expected-utility rule refers 33% of studies. Referring the same number by softmax confidence, entropy, mutual information or at random costs 1.34 to 1.38 of never referring, which is worse than referring nobody. The gain is modest and depends on the assumed costs, and most of it comes from the better-calibrated dropout head, not from the sampling; the deep ensemble matches MC dropout. See the project report for the full discussion.

## Repository layout

The repository holds four items at its root:

```
.
├── Algorithm3_MCDropout+Referral.ipynb   # the whole algorithm, Parts A-E, runs top to bottom
├── README.md
├── data/                                 # the four shared input files
│   ├── features_densenet169_ce.npy           # 40,005 x 1,664 pooled DenseNet-169 features (float16, ~130 MB)
│   ├── features_densenet169_ce_index.csv     # path, patient, study, body part, label, split per feature row
│   ├── splits.csv                            # patient-level train / val / test split
│   └── backbone_densenet169_ce.pt            # fine-tuned DenseNet-169 weights (~50 MB)
└── results/                              # everything the notebook produces
    ├── heads/                                # trained dropout heads and ensemble members (re-used, so training is skipped)
    ├── samples.npz                           # saved MC-dropout and ensemble samples
    ├── scores/                               # per-study probabilities, uncertainties and error flags, one CSV per method and split
    ├── figures/                              # 0_data, 1_head, 2_uncertainty, 3_policy, 4_test
    └── *.csv                                 # tables from each part (partB_*, partC_*, partD_*, partE_*)
```

**Where the backbone and feature files are:** Download the data.zip file from 'DenseNet Feature Backbone' under 'Releases', and place the 4 files within into `data/`. The feature file holds the pooled 1,664-number DenseNet-169 vector for every MURA image, extracted once from the shared backbone, so this notebook never re-runs the backbone or needs the raw images. From the backbone checkpoint only the 14-class linear head is used, as the single-pass softmax baseline.

> The feature file (~130 MB) is above GitHub's 100 MB limit for ordinary files, so it needs Git LFS (`git lfs install`, then pull as usual).

**When you run the notebook (on Colab or locally), these four items sit together inside one folder named `MURA_Alg3`.** The notebook reads `MURA_Alg3/data/` and writes to `MURA_Alg3/results/`. The folder name is not part of the repository, so you create it when you set up (below). The name is case-sensitive.

```
MURA_Alg3/
├── Algorithm3_MCDropout+Referral.ipynb
├── README.md
├── data/
└── results/
```

## Setup

**This code was built for Google Colab.** The notebook mounts Google Drive and reads and writes everything under one Drive folder, so the steps below assume Colab.

1. **Create `MURA_Alg3` on your Drive.** Download this branch (*Code → Download ZIP*, or clone it) and put its contents into a folder named `MURA_Alg3` at the top level of *My Drive*, so the notebook finds `MyDrive/MURA_Alg3/data/`. If you clone, use Git LFS so that the feature file downloads in full, not as a small pointer file.
2. **Check the path in the notebook.** In the Settings cell, `BASE_DIR` must be `"/content/drive/MyDrive/MURA_Alg3"` (and `"./MURA_Alg3"` for the local fallback). If you used another folder name or location, change it there.
3. **Open the notebook in Colab.** Open `MURA_Alg3/Algorithm3_MCDropout+Referral.ipynb` from Drive (right-click → *Open with → Google Colaboratory*), or open it from GitHub via *File → Open notebook → GitHub* and choose this repository and the `Algorithm3-MCDropout` branch. A notebook opened from GitHub still reads its data from `MyDrive/MURA_Alg3/`, so complete step 1 first.
4. **Pick a runtime.** Any runtime works. Part A runs on a CPU, and a GPU only speeds up the sampling slightly (T4 or CPU are both fine).
5. **Run all cells in order** (*Runtime → Run all*). The first cell mounts Drive and asks you to authorise access. No packages need installing: Colab already provides PyTorch, NumPy, pandas, scikit-learn and Matplotlib.
6. **First run versus later runs.** The first run trains the dropout heads (four dropout rates, then four more ensemble members), roughly a minute each, and saves them to `MURA_Alg3/results/heads/`. Later runs load the saved heads and finish in a couple of minutes. Set `RETRAIN = True` in the Part B settings to train from scratch again.

If a required file is missing, the notebook opens a Colab file picker so you can upload it; it is then copied into `MURA_Alg3/data/`. The notebook checks the data before using it (15 integrity checks, including that no patient appears in two splits) and stops with a list of failures if any check fails.

### Running outside Colab

The notebook also runs locally. Create the same `MURA_Alg3/` folder, install the packages (`torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`), and start Jupyter from the folder that **contains** `MURA_Alg3/`, because outside Colab the notebook looks for `./MURA_Alg3`. Open the notebook from inside `MURA_Alg3/`.

## Notebook structure

| Part | Sections | Content |
|---|---|---|
| A. Setup and data prep | 0 – 3 | Colab setup, loading, integrity checks, per-split tensors and study structure |
| B. MC-dropout head and ensemble | 4 – 8 | Dropout head with plain cross-entropy, dropout rate chosen on validation, deep ensemble, T = 30 passes |
| C. Uncertainty and calibration | 9 – 12 | Entropy, mutual information, error detection, ECE, reliability, temperature scaling |
| D. Expected-utility policy | 13 – 17 | Cost model, referral rule, baselines, risk-averse variant, cost sensitivity |
| E. Test-set evaluation | 18 – 24 | Metrics with bootstrap intervals, coverage curves, policy results, breakdowns by region and number of views |

Everything is chosen on the validation split and the test split is scored once, in Part E. The settings you are most likely to change are in the Settings cells of Parts A, B and D: file paths, dropout-rate grid, number of passes `MC_T`, ensemble size `ENSEMBLE_M`, and the cost assumptions `C_REF`, `RAD_SENS`, `RAD_SPEC` and `RATIOS`.

## Assumptions to keep in mind

- The cost ratio, the referral cost and the radiologist error rates are **assumptions, not measurements**; results are reported over a range of ratios and three referral costs.
- The backbone is frozen, so both uncertainty methods capture uncertainty in the head only.
- Each method uses one trained head, so the reported intervals reflect test-set sampling, not training variance.

## References

- Gal and Ghahramani. Dropout as a Bayesian Approximation. ICML 2016.
- Lakshminarayanan, Pritzel and Blundell. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS 2017.
- Kendall and Gal. What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision? NeurIPS 2017.
- Guo, Pleiss, Sun and Weinberger. On Calibration of Modern Neural Networks. ICML 2017.
- Ovadia et al. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS 2019.
- Rajpurkar et al. MURA: Large Dataset for Abnormality Detection in Musculoskeletal Radiographs. arXiv:1712.06957, 2017.
