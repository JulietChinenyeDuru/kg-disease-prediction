# I add HSDN symptom-disease knowledge features to logistic regression and compare it with plain logistic regression across training sizes and seeds
import ast, glob, os
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

DDX = "data/raw/ddxplus/"
SIZES = [500, 1000, 2000, 5000, 20000, 200000]
SEEDS = [1, 2, 3]

# ---------- 1. Patients, with the same limited-evidence test set as before ----------
RNG = np.random.default_rng(42)
pool = pd.read_csv(DDX + "release_train_patients.zip").sample(200_000, random_state=42).reset_index(drop=True)
test = pd.read_csv(DDX + "release_test_patients.zip")
for df in (pool, test):
    df["ev"] = df["EVIDENCES"].apply(ast.literal_eval)


def limit(ev, initial, k=3):
    others = [e for e in ev if e.split("_@_")[0] != initial]
    keep = list(RNG.choice(others, size=min(k, len(others)), replace=False)) if others else []
    return [initial] + keep


pool["lim"] = [limit(e, i) for e, i in zip(pool["ev"], pool["INITIAL_EVIDENCE"])]
test["lim"] = [limit(e, i) for e, i in zip(test["ev"], test["INITIAL_EVIDENCE"])]

vocab = {t: i for i, t in enumerate(sorted({t for ev in pool["ev"] for t in ev} | set(pool["INITIAL_EVIDENCE"])))}
labels = sorted(pool["PATHOLOGY"].unique())
lab_idx = {l: i for i, l in enumerate(labels)}
y_pool = pool["PATHOLOGY"].map(lab_idx).values
y_te = test["PATHOLOGY"].map(lab_idx).values

# ---------- 2. HSDN knowledge: TF-IDF weight of each symptom for each DDXPlus disease ----------
hsdn = pd.read_csv(glob.glob("data/raw/hsdn/*.txt")[0], sep="\t")
scol = next(c for c in hsdn.columns if "symptom" in c.lower())
dcol = next(c for c in hsdn.columns if "disease" in c.lower())
wcol = next((c for c in hsdn.columns if "tfidf" in c.lower().replace("-", "").replace(" ", "")), hsdn.columns[-1])
print(f"HSDN columns used: symptom={scol} | disease={dcol} | weight={wcol}")
hsdn[wcol] = pd.to_numeric(hsdn[wcol], errors="coerce").fillna(0)
wmax = hsdn[wcol].max()
weight = defaultdict(dict)
for s, d, w in zip(hsdn[scol], hsdn[dcol], hsdn[wcol]):
    weight[d.lower()][s] = w / wmax

dmap = pd.read_csv("results/hsdn_coverage.csv").fillna("")
dis_to_hsdn = dict(zip(dmap["ddxplus_disease"], dmap["hsdn_disease"].str.lower()))
emap = pd.read_csv("mappings/ddxplus_evidence_to_hsdn.csv")
ev_syms = {c: s.split(";") for c, s in zip(emap["evidence_code"], emap["hsdn_symptoms"])}
class_w = {lab_idx[l]: weight.get(dis_to_hsdn.get(l, ""), {}) for l in labels}
print(f"DDXPlus diseases with HSDN knowledge: {sum(1 for w in class_w.values() if w)}/{len(labels)} | evidence codes mapped: {len(ev_syms)}")


def kg_features(ev_lists):
    W = np.zeros((len(ev_lists), len(labels)), dtype=np.float32)
    B = np.zeros((len(ev_lists), len(labels)), dtype=np.float32)
    for r, ev in enumerate(ev_lists):
        syms = {s for t in ev for s in ev_syms.get(t.split("_@_")[0], [])}
        if not syms:
            continue
        for i, w in class_w.items():
            vals = [w[s] for s in syms if s in w]
            W[r, i] = sum(vals) / len(syms)
            B[r, i] = len(vals) / len(syms)
    return np.hstack([W, B])


def base_features(ev_lists, df):
    rows, cols = [], []
    for r, ev in enumerate(ev_lists):
        for t in ev:
            if t in vocab:
                rows.append(r)
                cols.append(vocab[t])
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ev_lists), len(vocab)))
    demo = np.column_stack([df["AGE"].values / 100.0, (df["SEX"] == "F").astype(float).values])
    return sparse.hstack([X, sparse.csr_matrix(demo)]).tocsr()


Xb_pool = base_features(list(pool["lim"]), pool)
Xb_te = base_features(list(test["lim"]), test)
Xk_pool = sparse.hstack([Xb_pool, sparse.csr_matrix(kg_features(list(pool["lim"])))]).tocsr()
Xk_te = sparse.hstack([Xb_te, sparse.csr_matrix(kg_features(list(test["lim"])))]).tocsr()


def evaluate(model, X_te):
    proba = np.zeros((len(y_te), len(labels)))
    proba[:, model.classes_] = model.predict_proba(X_te)
    pred = proba.argmax(1)
    top5 = np.argsort(-proba, axis=1)[:, :5]
    return (float(np.mean(pred == y_te)),
            float(np.mean([y_te[i] in top5[i] for i in range(len(y_te))])),
            f1_score(y_te, pred, average="macro"))


# ---------- 3. Learning curve ----------
rows = []
for size in SIZES:
    seeds = SEEDS if size < len(pool) else [1]
    for seed in seeds:
        idx = np.random.default_rng(seed).choice(len(pool), size=size, replace=False) if size < len(pool) else np.arange(len(pool))
        for name, Xtr, Xte in [("LR", Xb_pool, Xb_te), ("LR + HSDN features", Xk_pool, Xk_te)]:
            m = LogisticRegression(max_iter=500).fit(Xtr[idx], y_pool[idx])
            acc1, acc5, mf1 = evaluate(m, Xte)
            rows.append({"train_size": size, "seed": seed, "model": name,
                         "top1_accuracy": acc1, "top5_accuracy": acc5, "macro_f1": mf1})
            print(f"size={size:>6} seed={seed} {name:19s} top1={acc1:.4f} top5={acc5:.4f} macroF1={mf1:.4f}")

res = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
res.to_csv("results/hsdn_features_learning_curve.csv", index=False)
print("\nMean (and standard deviation) over seeds:")
print(res.groupby(["train_size", "model"])[["top1_accuracy", "macro_f1"]].agg(["mean", "std"]).round(4).to_string())
gain = res.pivot_table(index=["train_size", "seed"], columns="model", values="top1_accuracy")
gain = (gain["LR + HSDN features"] - gain["LR"]).groupby("train_size").agg(["mean", "min", "max"]).round(4)
print("\nTop-1 accuracy gain from HSDN features (mean, min, max over seeds):")
print(gain.to_string())
print("\nSaved results/hsdn_features_learning_curve.csv")
