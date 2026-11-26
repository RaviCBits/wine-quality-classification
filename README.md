# Red Wine Quality Classification: 5 ML Models Compared

## 1. Problem Statement
Predict the sensory quality score (an integer from 3 to 8) of a red *Vinho Verde* wine from its physicochemical lab measurements. This is a **multi-class classification** problem. Five models (Logistic Regression, Decision Tree, K-Nearest Neighbors, Gaussian Naive Bayes and Random Forest) are trained on the same preprocessed data and compared with Accuracy, AUC, Precision, Recall, F1 and MCC.

## 2. Dataset Description  [1 mark]
- **Source:** UCI Machine Learning Repository, *Wine Quality* (red wine subset). Cortez et al., 2009.
- **Why this dataset:** it is a real, tabular, multi-class problem with an imbalanced target and noisy class boundaries, so it separates models better than an easy, balanced dataset. It also contains duplicate rows, which makes the preprocessing step (and leakage prevention) meaningful.
- **Size:** 1,599 rows and 12 columns. After removing 240 duplicate rows, 1,359 rows remain.
- **Target variable:** `quality` (classes 3, 4, 5, 6, 7, 8).
- **Features (11, all numeric/continuous):** fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol. There are no categorical input features.
- **Class distribution (raw):** 3 → 10, 4 → 53, 5 → 681, 6 → 638, 7 → 199, 8 → 18. The dataset is strongly imbalanced: classes 5 and 6 make up about 83% of the data (see `outputs/class_distribution.png`).

## 3. GitHub Repository Link  [2 marks]
`<PASTE YOUR GITHUB REPOSITORY URL HERE>`

```
wine-quality-classification/
├── requirements.txt
├── README.md
├── test_data.csv                    # the 20% hold-out test set (272 rows)
├── data/winequality-red.csv         # source data
├── model/
│   ├── classification_models.py     # full pipeline (script)
│   ├── classification_models.ipynb  # same pipeline (notebook)
│   └── *.joblib                     # saved trained models (5 files)
└── outputs/                         # results.csv + charts
```

### How to run
```bash
pip install -r requirements.txt
python model/classification_models.py        # or open and run model/classification_models.ipynb
```
Running either file re-creates the saved models, `test_data.csv`, `outputs/results.csv` and the charts.

## 4. Preprocessing
| Step | What was done |
|---|---|
| Missing values | Checked with `isna()`: **0** missing values (a `dropna()` is kept in the code as a safeguard). |
| Duplicates | **240** duplicate rows found and removed *before* the split, so identical rows cannot appear in both train and test. |
| Encoding | Target `quality` encoded with `LabelEncoder` (3..8 → 0..5). The code also contains a `OneHotEncoder` branch for categorical inputs; it is a no-op here because all 11 features are numeric. |
| Scaling | `StandardScaler` applied only for the distance- and gradient-based models (Logistic Regression, KNN). Tree-based models and Naive Bayes do not need it. |
| Split | 80:20 `train_test_split`, **stratified** on the target, `random_state=2025` (1,087 train / 272 test). |
| Leakage control | The scaler lives inside an sklearn `Pipeline`, so it is fitted on training data only and merely applied to the test data. |

## 5. Models Used  [5 marks]
Model configurations (all use `random_state=2025` where applicable):

- **Logistic Regression:** `C=1.0`, `max_iter=2000`, standardized inputs.
- **Decision Tree:** `max_depth=6`, `min_samples_leaf=5`.
- **K-Nearest Neighbors:** `k=15`, distance-weighted, standardized inputs.
- **Naive Bayes:** Gaussian.
- **Random Forest:** 300 trees, default depth.

Metrics are computed on the 272-row test set. AUC is one-vs-rest, macro-averaged. Precision, Recall and F1 are **macro**-averaged, so every class counts equally. MCC is the multi-class Matthews correlation coefficient.

### Comparison table
| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|:--|--:|--:|--:|--:|--:|--:|
| Logistic Regression | 0.5735 | 0.8259 | 0.2399 | 0.2499 | 0.2426 | 0.3069 |
| Decision Tree | 0.5551 | 0.7589 | 0.3349 | 0.2975 | 0.3025 | 0.2998 |
| K-Nearest Neighbors | 0.5919 | 0.8111 | 0.2739 | 0.2725 | 0.2693 | 0.3380 |
| Naive Bayes (Gaussian) | 0.5625 | 0.7248 | 0.3823 | 0.3627 | 0.3690 | 0.3290 |
| Random Forest (Ensemble) | **0.6250** | **0.8419** | 0.2849 | 0.2855 | 0.2815 | **0.3910** |

### Graphical representation  [2 marks]
![Metrics comparison](outputs/metrics_comparison.png)

![Confusion matrices](outputs/confusion_matrices.png)

### Observations  [3 marks]
| Model | Observation |
|---|---|
| Logistic Regression | Accuracy is 0.57 and AUC is a strong 0.83, so its probability ranking is good. It has the weakest macro precision, recall and F1 (about 0.24) because a linear boundary essentially never predicts classes 3, 4 or 8 correctly and collapses almost everything into 5, 6 and 7. |
| Decision Tree | It has the lowest accuracy (0.56) and a modest AUC (0.76). A single depth-limited tree gives coarse, step-like probabilities. It does pick up some of the minority class 4, which helps its macro scores relative to Logistic Regression and KNN. |
| K-Nearest Neighbors | Accuracy is 0.59, AUC 0.81 and MCC 0.34, a solid result once features are scaled. Neighbourhoods are dominated by classes 5 and 6, so rare classes are never predicted. |
| Naive Bayes | It has the lowest AUC (0.72) and accuracy of 0.56, since its feature-independence assumption is violated (for example density, alcohol and acidity are correlated). It does have the **best macro precision, recall and F1** (about 0.37), because it predicts the rare classes (3, 4 and 8) more often than any other model. That is why those macro scores look better while accuracy does not. |
| Random Forest | **Best accuracy (0.625), AUC (0.842) and MCC (0.391).** Averaging 300 decorrelated trees reduces the variance of a single tree and captures non-linear feature interactions. It still never predicts classes 3, 4 or 8. |

**Overall:** Random Forest is the best overall model, since it leads on accuracy, AUC and MCC. Macro precision/recall/F1 are low for every model (0.24–0.38) because the rare classes (3, 4, 8) have only 2, 11 and 3 test samples and are almost never predicted correctly. This is a data-imbalance problem more than a model-choice problem. Accuracy alone would hide this, which is why MCC and macro metrics are reported alongside it. Class weighting, resampling, or merging the quality scores into 3 bands are natural next steps.

## 6. Screenshot of Execution on BITS Virtual Lab  [2 marks]
`<INSERT YOUR BITS VIRTUAL LAB SCREENSHOT HERE>`
