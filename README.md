# Industrial Failure Classification — A Comparative Analysis of Machine Learning Techniques

Companion code for the paper:

> Rind, M. M., Bhatti, S. F., **Pathan, M.**, & Hyder, M. (2026). *A Comparative Analysis of Machine Learning Techniques for Industrial Failure Classification.* Journal of Magnetism and Its Applications, 6(2), 281–295.
> 📄 [Read the paper](https://www.jourmag.org/index.php/jma/article/view/177)

## Overview

This project compares seven machine learning classifiers on the **AI4I 2020 Predictive Maintenance Dataset** for two tasks:

1. **Binary classification** — will the machine fail? (`Machine failure`)
2. **Multiclass classification** — which failure type? (`Failure Type`: TWF, HDF, PWF, OSF, RNF, or No Failure)

## Key Results (from the paper)

| Model | Binary Accuracy | Binary Macro-F1 | Multiclass Macro-F1 |
|---|---|---|---|
| **Random Forest** | **98.70%** | **89.18%** | **57.26%** |
| Gradient Boosting | — | — | — |
| Decision Tree | — | — | — |
| Support Vector Machine | — | — | — |
| Logistic Regression | — | — | — |
| K-Nearest Neighbors | — | — | — |
| Naive Bayes | — | — | — |

Random Forest was the strongest overall model. The multiclass task is considerably harder: the rarest failure types are the most frequently missed, which the paper discusses in detail.

## Dataset

AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository):
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Download `ai4i2020.csv` and place it in the project root (or pass its path with `--data`).

## Usage

```bash
pip install -r requirements.txt
python failure_classification.py --data ai4i2020.csv
```

The script trains all seven classifiers, evaluates them on a held-out test set, and prints a comparison table for both tasks.

## Author

**Muzzamil Pathan** — PhD Candidate in Software Development, University of Fairfax
🌐 [muzzamilpathan.com](https://muzzamilpathan.com) · [Google Scholar](https://scholar.google.com/citations?hl=en&user=ctSanOMAAAAJ) · [ORCID](https://orcid.org/0009-0002-2578-6188)
