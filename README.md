# Arabic News Headline Classification

**Course:** ARTI 501 (NLP) | **Group:** 4 | **Section:** 9MA2
**Members:** Hadi Alhajji, Omar Alsubgh, Mohammed Alkaboor

## Overview

Can pretrained Arabic language representations improve the classification of short Arabic news headlines compared with a traditional TF-IDF-based approach?

This project classifies Arabic news **headlines** into six topics and compares two methods on the same held-out test set:

| | Method | Representation | Classifier |
|---|---|---|---|
| 1 | TF-IDF baseline | Word and character n-grams (`char_wb`, 2-5) | Logistic Regression |
| 2 | Pretrained Arabic model | Frozen `aubmindlab/bert-base-arabertv02`, mean pooling, L2-normalised 768-d vectors | Logistic Regression |

Final accuracy and macro-F1 for both methods are in **Section 5.1** of the notebook.

## Dataset

**ANT Corpus v2.1** (Arabic News Texts, multi-source) by Chouigui, Ben Khiroun and Elayeb.
- Project page: https://antcorpus.github.io
- Data repository: https://github.com/antcorpus/antcorpus.multisource.data (tag `v2.1`)

Only the article **title** is used as input; the label is the `CAT` tag. The six categories are `culture`, `economy`, `internationalNews`, `middleEast`, `sport` and `technology`.

The tag `v2.1` contains 31,525 article files. The raw corpus is **not stored in this repository**. The notebook downloads it automatically (see below).

## Repository structure

```
.
├── 9MA2Group4 - Arabic News Classification.ipynb   # main notebook
├── requirements.txt                                # package versions
├── data/
│   ├── splits/                  # train.csv, dev.csv, test.csv, split_assignment.csv
│   ├── ant_v2.1_titles_raw.csv  # extracted raw headlines
│   ├── ambiguous_conflicting_labels.csv
│   └── arabert_embeddings.npz   # saved Method 2 embeddings
├── models/                      # saved Method 2 classifier (.joblib)
├── outputs/                     # saved Method 1 pipeline and result tables
├── figures/                     # figures used in the report
└── reports/
```

## Setup

Tested with Python 3.11. Exact package versions are in `requirements.txt`.

```bash
git clone https://github.com/HADIJJM/Arabic-News-Classification.git
cd Arabic-News-Classification
pip install -r requirements.txt
jupyter notebook
```

Requirements:
- **git** installed (the notebook uses it to download the corpus).
- **Internet access** on the first run, to download the corpus and the AraBERT weights from Hugging Face (cached afterwards).
- A GPU is optional. Method 2 runs on CPU, only slower when extracting embeddings.

## How to run

1. Open `9MA2Group4 - Arabic News Classification.ipynb`.
2. Choose **Kernel > Restart & Run All**. All cells run in order; the corpus is cloned into `data/antcorpus.multisource.data/` if it is not already there.
3. Random seed is fixed (`RANDOM_STATE = 42`), and the train/dev/test split is saved in `data/splits/` so results are identical across runs.

If the automatic download fails, clone the corpus manually:

```bash
git clone --depth 1 --branch v2.1 https://github.com/antcorpus/antcorpus.multisource.data data/antcorpus.multisource.data
```

## Try it: classify a new headline (no retraining)

The notebook ends with a **Try it** cell. It loads the saved models, so nothing is retrained.

```python
try_it("البنك المركزي يرفع أسعار الفائدة")   # new Arabic headline
try_it("")                                    # blank input -> helpful message
```

Saved models used by this cell:
- `outputs/method1_tfidf_logreg.joblib` (Method 1)
- `models/method2_arabert_logreg.joblib` (Method 2)

## Method notes

- **Preprocessing:** Arabic normalisation (full level for Method 1, light level for Method 2).
- **Splitting:** exact and near-duplicate headlines are grouped (word-set Jaccard >= 0.6) and a stratified 70/15/15 split is made at group level, so related headlines never cross train/dev/test.
- **Tuning:** hyperparameters are chosen on the development set by macro-F1; the test set is evaluated once.

## Credits

- ANT Corpus v2.1: Chouigui, Ben Khiroun and Elayeb.
- AraBERT (`aubmindlab/bert-base-arabertv02`): AUB MIND Lab.
- Libraries: scikit-learn, PyTorch, Hugging Face Transformers, pandas, NumPy, SciPy, Matplotlib.
