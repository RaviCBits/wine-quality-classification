"""
Red Wine Quality (UCI) - multi-class classification with 5 models.

Run from the project root:   python model/classification_models.py
"""
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef,
                             confusion_matrix)

warnings.filterwarnings("ignore")
SEED = 2025
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "winequality-red.csv")
OUT = os.path.join(ROOT, "outputs")
MODEL_DIR = os.path.join(ROOT, "model")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ Step 1
df = pd.read_csv(DATA)
TARGET = "quality"
print("Shape:", df.shape)
print("\nFeature types:\n", df.dtypes)
print("\nClass distribution (raw):\n", df[TARGET].value_counts().sort_index())

# ------------------------------------------------------------------ Step 2
print("\nMissing values per column:\n", df.isna().sum().sum(), "in total")
df = df.dropna()                                   # no-op here, kept for safety
n_dup = df.duplicated().sum()
print("Duplicate rows:", n_dup)
df = df.drop_duplicates().reset_index(drop=True)   # drop BEFORE split: no leakage
print("Shape after de-duplication:", df.shape)

# class distribution plot
plt.figure(figsize=(6, 4))
sns.countplot(x=TARGET, data=df, color="#4C78A8")
plt.title("Class distribution after removing duplicates")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "class_distribution.png"), dpi=150); plt.close()

X = df.drop(columns=[TARGET])
y_raw = df[TARGET]
le = LabelEncoder()                                # target encoding: 3..8 -> 0..5
y = le.fit_transform(y_raw)
class_names = [str(c) for c in le.classes_]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)   # 80:20, stratified
print("\nTrain:", X_train.shape, " Test:", X_test.shape)

cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

def make_pre(scale):
    """Preprocessor; fitted inside the pipeline on training data only."""
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

# ------------------------------------------------------------------ Step 3
models = {
    "Logistic Regression": Pipeline([("pre", make_pre(True)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))]),
    "Decision Tree": Pipeline([("pre", make_pre(False)),
        ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=SEED))]),
    "K-Nearest Neighbors": Pipeline([("pre", make_pre(True)),
        ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance"))]),
    "Naive Bayes (Gaussian)": Pipeline([("pre", make_pre(False)),
        ("clf", GaussianNB())]),
    "Random Forest": Pipeline([("pre", make_pre(False)),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=None,
                                       min_samples_leaf=1, random_state=SEED, n_jobs=-1))]),
}

rows, cms = [], {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    # classes missing from y_test are impossible here (stratified), but guard anyway
    auc = roc_auc_score(y_test, proba, multi_class="ovr", average="macro",
                        labels=np.arange(len(class_names)))
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "AUC": auc,
        "Precision": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "F1": f1_score(y_test, pred, average="macro", zero_division=0),
        "MCC": matthews_corrcoef(y_test, pred),
    })
    cms[name] = confusion_matrix(y_test, pred, labels=np.arange(len(class_names)))
    joblib.dump(pipe, os.path.join(MODEL_DIR, name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".joblib"))

res = pd.DataFrame(rows).set_index("Model").round(4)
res.to_csv(os.path.join(OUT, "results.csv"))
print("\n", res.to_string())
print("\nMarkdown table:\n", res.reset_index().to_markdown(index=False))

# test data (original quality labels) for the repo
test_out = X_test.copy(); test_out[TARGET] = le.inverse_transform(y_test)
test_out.to_csv(os.path.join(ROOT, "test_data.csv"), index=False)

# ------------------------------------------------------------------ Graphs
ax = res.plot(kind="bar", figsize=(11, 5), width=0.8, colormap="tab10")
ax.set_title("Model comparison on the held-out test set"); ax.set_ylabel("Score")
ax.set_ylim(0, 1); ax.set_xlabel(""); plt.xticks(rotation=20, ha="right"); plt.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.25))
plt.tight_layout(); plt.savefig(os.path.join(OUT, "metrics_comparison.png"), dpi=150); plt.close()

fig, axes = plt.subplots(2, 3, figsize=(14, 8)); axes = axes.ravel()
for a, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=class_names, yticklabels=class_names)
    a.set_title(name, fontsize=11); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
axes[-1].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=150); plt.close()
print("\nDone. Outputs saved in", OUT)
