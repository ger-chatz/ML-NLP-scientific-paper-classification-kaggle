# Scientific Paper Classification — 1st Place Kaggle Solution

A multi-source machine-learning solution for classifying scientific papers by research field using abstract text, publication metadata and citation-network information.

**Category:** Machine Learning & NLP  
**Topics:** Text Classification, Scientific NLP, Graph Machine Learning, Ensemble Learning, Probability Calibration

---

## Project Overview

This project was developed for a Kaggle competition focused on the probabilistic classification of scientific papers.

The dataset contained a large citation network of research papers. For each hidden test paper, the goal was to predict a probability distribution across seven publication categories. Because the competition metric was multiclass log loss, the solution needed not only to select the correct class, but also to produce reliable and well-calibrated probabilities.

The final solution achieved **1st place** in the competition.

---

## Goal

The main objective was to build a model that could classify each scientific paper by combining several complementary sources of information:

- the semantic content of its abstract;
- publication-year and author-related metadata;
- relationships between papers in the citation network.

A central challenge was to combine these signals without producing overconfident predictions, since incorrect high-confidence probabilities are heavily penalised by log loss.

---

## Available Data

The project used the following competition files:

| File | Information |
|---|---|
| `abstracts.txt` | Scientific abstracts and domain-specific terminology |
| `authors.txt` | Author information and repeated author patterns |
| `years.txt` | Publication year information |
| `edgelist.txt` | Citation-network relationships |
| `y_train.txt` | Known labels for training papers |
| `y_test.txt` | IDs of the hidden test papers |

Papers with missing abstracts were retained rather than removed, because their metadata and citation relationships could still provide useful information.

---

## Modelling Approach

The solution was developed progressively, beginning with simple baselines and moving towards a layered ensemble.

### 1. Text baselines

Initial models used bag-of-words and TF-IDF representations of the abstracts with linear classifiers. These experiments established a reliable validation and submission pipeline and confirmed that abstract text was the strongest individual signal.

### 2. Feature engineering

Additional feature families included:

- TF-IDF word and phrase features;
- SVD-compressed text representations;
- publication-year features;
- author-based patterns and priors;
- citation degrees and neighbourhood statistics;
- citation-neighbour label evidence.

### 3. Machine-learning models

Several model families were evaluated, including:

- Logistic Regression;
- Multi-Layer Perceptrons;
- LightGBM;
- SciBERT;
- graph-based and embedding-based models.

SciBERT provided a strong representation of scientific language, while graph models captured relationships that could not be identified from the abstracts alone.

### 4. Ensemble modelling

The strongest text, metadata and graph models were combined through probability blending. The final system was not a single classifier, but a layered ensemble built around a strong SciBERT and metadata prediction anchor.

### 5. Conservative graph correction

Citation-based corrections were applied only when the graph evidence was sufficiently reliable. Papers without strong citation-neighbour agreement remained close to the main ensemble predictions.

### 6. Probability calibration

A small final probability-sharpening step was used to improve confidence calibration for multiclass log loss without usually changing the predicted class.

---

## Final Pipeline

```text
Scientific abstracts ──► Text models / SciBERT ─────────┐
                                                        │
Authors and years ─────► Metadata features ─────────────┼─► Ensemble blending
                                                        │
Citation network ──────► Graph and embedding models ────┘
                                                               │
                                                               ▼
                                                 Selective graph correction
                                                               │
                                                               ▼
                                                   Probability calibration
                                                               │
                                                               ▼
                                                     Final class probabilities
```

The winning strategy relied on complementary information rather than a single model:

- **Text** captured the scientific content.
- **Metadata** captured author and publication-time patterns.
- **Graph features** captured citation relationships.
- **Ensembling** reduced model-specific errors.
- **Calibration** improved the quality of the submitted probabilities.

---

## Result

The final model achieved:

- **Final rank:** 1st place
- **Private leaderboard log loss:** 0.3481
- **Public leaderboard log loss:** 0.3579

Lower log loss is better.

---

## Repository Structure

```text
scientific-paper-classification-kaggle/
│
├── README.md
├── scientific_paper_classification.ipynb
├── requirements.txt
│
├── data/
│   └── README.md
│
└── outputs/
    └── example_submission.csv
```

The original competition data are not included in this repository. Add the competition files to the `data/` directory before running the notebook.

---

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/ger-chatz/scientific-paper-classification-kaggle.git
cd scientific-paper-classification-kaggle
```

2. Create and activate a Python environment.

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Place the competition files inside the `data/` directory.

5. Open and run:

```text
scientific_paper_classification.ipynb
```

Some transformer and graph experiments may require substantial memory and a GPU-enabled environment such as Google Colab.

---

## Main Technologies

- Python
- pandas and NumPy
- scikit-learn
- LightGBM
- PyTorch
- Hugging Face Transformers
- SciBERT
- Graph-based feature engineering
- Ensemble learning
- Probability calibration

---

## Key Lessons

- Scientific-domain transformers can capture information missed by generic text representations.
- Citation relationships provide valuable complementary evidence.
- Strong local validation does not always translate to leaderboard improvement.
- Conservative corrections can be more reliable than aggressively replacing a strong model.
- In probabilistic classification, calibration matters as much as the predicted class.

---

## Author

**Gerasimos Chatzopoulos**  
MSc in Artificial Intelligence & Data Science, Athens University of Economics and Business

Portfolio: [ger-chatz.github.io/-](https://ger-chatz.github.io/-/)
