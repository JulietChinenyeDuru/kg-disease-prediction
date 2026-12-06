# I train logistic regression and XGBoost baselines on DDXPlus with full and limited symptom information and save the results
import ast, os, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

RNG = np.random.default_rng(42)
N_TRAIN = 200_000
DDX = "data/raw/ddxplus/"

train = pd.read_csv(DDX + "release_train_patients.zip").sample(N_TRAIN, random_state=42)
test = pd.read_csv(DDX + "release_test_patients.zip")
for df in (train, test):
    df["ev"] = df["EVIDENCES"].apply(ast.literal_eval)


def limit(ev, initial, k=3):
    others = [e for e in ev if e.split("_@_")[0] != initial]
    keep = list(RNG.choice(others, size=min(k, len(others)), replace=False)) if others else []
    return [initial] + keep


vocab = {t: i for i, t in enumerate(sorted({t for ev in train["ev"] for t in ev} | set(train["INITIAL_EVIDENCE"])))}
labels = sorted(train["PATHOLOGY"].unique())
lab_idx = {l: i for i, l in enumerate(labels)}


def featurise(ev_lists, df):
    rows, cols = [], []
    for r, ev in enumerate(ev_lists):
        for t in ev:
            if t in vocab:
                rows.append(r)
                cols.append(vocab[t])
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ev_lists), len(vocab)))
    extra = np.column_stack([df["AGE"].values / 100.0, (df["SEX"] == "F").astype(float).values])
    return sparse.hstack([X, sparse.csr_matrix(extra)]).tocsr()


def topk(proba, y, k):
    top = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


y_tr = train["PATHOLOGY"].map(lab_idx).values
y_te = test["PATHOLOGY"].map(lab_idx).values
settings = {
    "full": (list(train["ev"]), list(test["ev"])),
    "limited": ([limit(e, i) for e, i in zip(train["ev"], train["INITIAL_EVIDENCE"])],
                [limit(e, i) for e, i in zip(test["ev"], test["INITIAL_EVIDENCE"])]),
}
models = {
    "LogisticRegression": lambda: LogisticRegression(max_iter=300),
    "XGBoost": lambda: XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.2, tree_method="hist", n_jobs=-1),
}

results = []
for setting, (ev_tr, ev_te) in settings.items():
    X_tr, X_te = featurise(ev_tr, train), featurise(ev_te, test)
    for name, make in models.items():
        t0 = time.time()
        model = make().fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)
        pred = proba.argmax(axis=1)
        row = {
            "setting": setting, "model": name,
            "top1_accuracy": round(topk(proba, y_te, 1), 4),
            "top5_accuracy": round(topk(proba, y_te, 5), 4),
            "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
            "train_minutes": round((time.time() - t0) / 60, 1),
        }
        results.append(row)
        print(row)

os.makedirs("results", exist_ok=True)
pd.DataFrame(results).to_csv("results/baselines.csv", index=False)
print("\nSaved results/baselines.csv")