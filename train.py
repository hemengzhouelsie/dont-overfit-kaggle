from pathlib import Path
import pandas as pd, numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR               
OUT_DIR = PROJECT_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

print("Project at:", PROJECT_DIR)
print("Data dir  :", DATA_DIR)
print("Output dir:", OUT_DIR)


train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")

X_train = train.drop(columns=["id", "target"])
y_train = train["target"].astype(int)
X_test  = test.drop(columns=["id"])

print("Train shape:", X_train.shape, " Test shape:", X_test.shape)


cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=42)

def cv_auc_mean_std(model):
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    return scores.mean(), scores.std()

def save_submission(model, filename):
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:, 1]
    path = OUT_DIR / filename
    pd.DataFrame({"id": test["id"], "target": preds}).to_csv(path, index=False)
    print("Saved:", path)



from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

l1_grid = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
best_l1 = None

print("\n=== L1 (liblinear) sweep ===")
for C in l1_grid:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="l1",
            solver="liblinear",  
            C=C,
            max_iter=6000
        ))
    ])
    mean_auc, std_auc = cv_auc_mean_std(pipe)
    print(f"C={C:<4}  mean={mean_auc:.4f}  std={std_auc:.4f}")
    if (best_l1 is None) or (mean_auc > best_l1[1]) or (mean_auc == best_l1[1] and std_auc < best_l1[2]):
        best_l1 = (C, mean_auc, std_auc)

print("Best L1:", best_l1)


best_C = best_l1[0]
final_l1 = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(penalty="l1", solver="liblinear", C=best_C, max_iter=6000))
])
save_submission(final_l1, f"submission_L1_C{best_C}.csv")

