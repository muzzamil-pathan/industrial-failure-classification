# Industrial Failure Classification — A Comparative Analysis of Machine Learning Techniques

Companion code for the paper:

> Rind, M. M., Bhatti, S. F., **Pathan, M.**, & Hyder, M. (2026). *A Comparative Analysis of Machine Learning Techniques for Industrial Failure Classification.* Journal of Magnetism and Its Applications, 6(2), 281–295.
> 📄 [Read the paper](https://www.jourmag.org/index.php/jma/article/view/177)

## Overview

This project compares seven machine learning classifiers on the **AI4I 2020 Predictive Maintenance Dataset** for two tasks:

1. **Binary classification** — will the machine fail? (`Machine failure`)
2. **Multiclass classification** — which failure type? (`Failure Type`: TWF, HDF, PWF, OSF, RNF, or No Failure)

## Results

| Model | Binary Accuracy | Binary Macro-F1 | Multiclass Macro-F1 |
|---|---|---|---|
| **Random Forest** | **98.70%** | **89.18%** | **57.26%** |
| Gradient Boosting | — | — | — |
| Decision Tree | — | — | — |
| Support Vector Machine | — | — | — |
| Logistic Regression | — | — | — |
| K-Nearest Neighbors | — | — | — |
| Naive Bayes | — | — | — |

Dataset: AI4I 2020 predictive maintenance dataset.

- Binary failure classification: Random Forest performed best - 98.70% accuracy, 89.18% macro-F1.
- Multiclass failure-type classification: macro-F1 57.26%; the rarest failure types are the hardest to detect.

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


## Limitations

- Results are from the AI4I 2020 dataset only; performance on real plant data may differ.
- Multiclass macro-F1 (57.26%) is well below binary performance (98.70% accuracy, 89.18% macro-F1), so rare failure types remain the hardest to classify and should not be judged by accuracy alone.
- Seven classifiers were compared; other model families and imbalance-handling strategies were outside the scope of the published study.

## How to Cite

Rind, M. M., Bhatti, S. F., Pathan, M., & Hyder, M. (2026). A Comparative Analysis of Machine Learning Techniques for Industrial Failure Classification. *Journal of Magnetism and Its Applications*, *6*(2), 281-295. Published November 30, 2026. https://www.jourmag.org/index.php/jma/article/view/177
