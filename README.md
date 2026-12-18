[![DOI](https://zenodo.org/badge/github/1502471885.svg)](https://doi.org/10.5281/zenodo.25396522)

# EEG-based epileptic seizure detection — patient specificity

Code and analysis pipeline for EEG-based epileptic seizure detection using
the CHB-MIT and TUSZ corpora. The repository contains the notebooks that
build the datasets, train and evaluate the classifiers, and run the
inter-patient covariance, delta and coefficient-of-variation analyses.

## What this repository contains

- **Dataset generation** (`notebooks/1a_*`, `notebooks/1b_*`): segment EEG
  into 4-second windows, label each window with one of four classes
  (`interictal`, `pre_ictal`, `ictal`, `pos_ictal`), and extract 24 temporal
  and spectral features per channel.
- **Model training and evaluation** (`notebooks/2a_*`, `notebooks/2b_*`):
  compare Random Forest, SVM (RBF) and Gradient Boosting on same-patient,
  cross-patient, leave-one-out and learning-curve experiments. Binary
  (ictal vs non-ictal) evaluation is derived from the 4-class predictions.
- **Inter-patient analysis** (`notebooks/3_*`): covariance between patients,
  PCA, and delta / coefficient-of-variation of features relative to the
  interictal state.

## Repository structure

```
eeg-seizure-patient-specificity/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── .zenodo.json
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py       # reads .env and exposes paths and constants
│   ├── features.py     # temporal and spectral EEG features
│   └── evaluation.py   # metrics, result saving, binary evaluation, curves
└── notebooks/
    ├── 1a_generate_dataset_chbmit.ipynb
    ├── 1b_generate_dataset_tusz.ipynb
    ├── 2a_train_evaluate_chbmit.ipynb
    ├── 2b_train_evaluate_tusz.ipynb
    └── 3_covariance_delta_analysis.ipynb
```

## Data

- **CHB-MIT Scalp EEG Database** — PhysioNet:
  <https://physionet.org/content/chbmit/>. Open access, no credentialing
  required (follow the PhysioNet license for the downloaded files).
- **TUSZ (TUH EEG Seizure Corpus)** — TUH EEG Corpus:
  <https://www.isip.piconepress.com/projects/tuh_eeg/html/overview.shtml>.
  Requires credentialing and a data use agreement. Do NOT redistribute
  TUSZ data or derived feature files; each user must download the corpus
  themselves after approval.

Processed CSVs (`datasets/`) and results (`results/`) are ignored by Git.

## Requirements

- Python 3.11 or newer
- Dependencies listed in `requirements.txt`

The exact versions used to produce the original results were not fully
recovered. The following versions were captured from the original
installation logs and are pinned:

- `numpy==2.5.1`
- `pandas==3.0.3`
- `matplotlib==3.11.0`
- `scikit-learn==1.9.0`

For `scipy`, `mne`, `python-dotenv`, `jupyter` and `ipykernel`, only a
minimum version is specified. The original runs used Python 3.13 and newer
library versions; the notebooks also work on Python 3.11+. If you need
bit-exact reproduction of the original numbers, contact the authors for
the full `pip freeze` output.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name eeg --display-name "Python 3.11 (eeg)"
```

## Configuration

Copy `.env.example` to `.env` and fill in the absolute paths:

```bash
cp .env.example .env
```

```dotenv
PROJECT_BASE_DIR=/absolute/path/to/eeg_data
CHBMIT_RAW_DIR=${PROJECT_BASE_DIR}/chbmit
TUSZ_RAW_DIR=${PROJECT_BASE_DIR}/TUSZ
DATASETS_DIR=${PROJECT_BASE_DIR}/datasets
RESULTS_DIR=${PROJECT_BASE_DIR}/results
RANDOM_SEED=42
TUSZ_SPLIT=train
```

`src/config.py` loads `.env` automatically. Notebooks that run from
`notebooks/` add the repository root to `sys.path` in order to import `src`.

## Execution order

Run the notebooks in the order below. Times are rough estimates on a
machine with 16–32 GB RAM; TUSZ is the expensive part.

| Step | Notebook | Notes | Approx. time | RAM |
|---|---|---|---|---|
| 1 | `1a_generate_dataset_chbmit.ipynb` | Builds the CHB-MIT CSV (78,704 windows). | 1–3 h | 8–16 GB |
| 2 | `1b_generate_dataset_tusz.ipynb` | Run three times with `TUSZ_SPLIT=train`, `dev`, `eval` in `.env`. | 3–10 h per split | 8–16 GB |
| 3 | `2a_train_evaluate_chbmit.ipynb` | Train/evaluate models and learning curves. | 1–4 h per experiment set | 16 GB+ |
| 4 | `2b_train_evaluate_tusz.ipynb` | TUSZ training needs substantial RAM. | 2–8 h | 20 GB+ |
| 5 | `3_covariance_delta_analysis.ipynb` | Covariance, PCA, delta and CV analyses on the CHB-MIT CSV. | 5–20 min | 4–8 GB |

## Experiment configurations

Notebook 2A (`EXPERIMENTS`) supports:

- `same_patient_train_test` — random train/test split of one patient.
- `cross_patient_train_test` — train on `TRAIN_PATIENTS`, test on
  `TEST_PATIENTS`.
- `leave_one_out` — train on all patients except `LEAVE_OUT_PATIENT`.
- `full_dataset_split` — random split of the full dataset.
- `curve_target_patient` — fixed 10% base of other patients plus
  `TARGET_PATIENT_PROPORTIONS = [0, 10, 20, 30, 40, 50, 60, 70]`% of the
  target patient; test on the remaining target-patient windows.
- `curve_others_base` — `OTHERS_BASE_PROPORTIONS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]`%
  of other patients; test on 100% of the target patient.
- `curve_combined_base_and_patient` — `COMBINED_PAIRS = list(zip(OTHERS_BASE_PROPORTIONS, TARGET_PATIENT_PROPORTIONS))`,
  i.e. `(10,0), (20,10), (30,20), (40,30), (50,40), (60,50), (70,60), (80,70)`
  (8 pairs).

The default target/leave-out patient is `chb01`; the cross-patient setup
uses train `chb02` and test `chb01`.

Notebook 2B supports `train_eval` (official TUSZ train → eval protocol),
`train_dev_eval` and `full_dataset_split`.

## Reproducibility

- Random seed: `RANDOM_SEED=42` (set in `.env`, applied to NumPy, Python
  `random`, scikit-learn models and dataset balancing).
- `PYTHONHASHSEED=42` must be set before the kernel starts, e.g.:

  ```bash
  PYTHONHASHSEED=42 jupyter lab
  ```

  Setting `os.environ["PYTHONHASHSEED"]` inside a notebook cell has no
  effect on the running interpreter.
- `n_jobs=1` in Random Forest to keep determinism.
- Imputation strategy after removing `inf`: **median** for CHB-MIT
  (notebook 2A) and **mean** for TUSZ (notebook 2B).
- Window length: 4 s; pre-ictal and post-ictal intervals: 5 min;
  interictal balancing ratio: 2× (per file; two-step interictal
  completion for TUSZ).
- Binary evaluation (ictal vs non-ictal) recollapses the four classes as
  `interictal`, `pre_ictal`, `pos_ictal` → `non_ictal` and `ictal` → `ictal`.

## Outputs

Notebook 1A writes `DATASETS_DIR/chbmit/dataset_complete_chbmit.csv`
(or `dataset_<patient>.csv` for a subset), separator `;`.

Notebook 1B writes `DATASETS_DIR/tusz/dataset_tusz_<split>.csv`.

Notebook 2A writes per-experiment folders under `RESULTS_DIR/chbmit/`:
`results_<exp>.txt`, `confusion_matrix_<model>_<exp>.png`,
`model_comparison_<exp>.png`, `comparison_table_<exp>.csv`. The final cell
adds `binary_<exp>/` (for original experiments only) with
`binary_metrics_<model>_<exp>.txt` and
`binary_confusion_matrix_<model>_<exp>.png`, and consolidates the learning
curves into `learning_curve_target_patient_chb01.csv/.png` and
`learning_curve_others_base_chb01.csv/.png`.

Notebook 2B writes per-experiment folders under `RESULTS_DIR/tusz/` with
the same file names, plus `binary_<exp>/` (for original experiments only).

Notebook 3 writes to `RESULTS_DIR/covariance_analysis/`:
`heatmap_covariance_<class>.png`, `violin_covariance_by_class.png`,
`pca_patients_by_class.png`, `covariance_analysis_results.txt`,
`delta_cv_mean_by_class.png`, `delta_cv_by_feature_top10.png`,
`delta_cv_by_feature_remaining.png`, `delta_separation_analysis.txt`,
`delta_by_feature.csv`.

## License

MIT — see [LICENSE](LICENSE). This license applies to the source code only.
Third-party datasets (CHB-MIT, TUSZ) are governed by their own licenses.
The TUSZ corpus requires credentialing and must not be redistributed.
