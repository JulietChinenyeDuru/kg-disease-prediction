# I add knowledge-graph symptom-disease evidence features to logistic regression and compare it with plain logistic regression across training sizes and seeds
import ast, os, time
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

# ---------- 2. Knowledge graph: which nodes each DDXPlus disease is linked to ----------
nodes = pd.read_csv("data/processed/kg_nodes.csv", dtype=str)
edges = pd.read_csv("data/processed/kg_edges.csv")
node_key = {(t, i): int(n) for n, t, i in zip(nodes["node_idx"], nodes["node_type"], nodes["primekg_id"])}
pos = edges[edges["relation"] != "disease_phenotype_negative"]
neighbours = defaultdict(set)
for s, d in zip(pos["src"], pos["dst"]):
    neighbours[s].add(d)
    neighbours[d].add(s)
php = edges[edges["relation"] == "phenotype_phenotype"]
parents = defaultdict(set)
for s, d in zip(php["src"], php["dst"]):
    parents[s].add(d)
    parents[d].add(s)

dmap = pd.read_csv("mappings/ddxplus_disease_to_primekg.csv", dtype=str).fillna("")
emap = pd.read_csv("mappings/ddxplus_evidence_to_primekg.csv", dtype=str).fillna("")
dis_node = {r["ddxplus_disease"]: node_key.get(("disease", r["primekg_id"])) for _, r in dmap.iterrows() if r["primekg_id"]}
ev_node = {}
for _, r in emap.iterrows():
    if r["primekg_id"]:
        nt = "disease" if r["node_type"] == "disease" else "effect/phenotype"
        ev_node[r["evidence_code"]] = node_key.get((nt, r["primekg_id"]))

# A disease "supports" an evidence node if they are linked directly, or through one step of the symptom hierarchy
support = {}
for lab, i in lab_idx.items():
    dn = dis_node.get(lab)
    if dn is None:
        continue
    direct = neighbours[dn] | {dn}
    expanded = set(direct)
    for n in direct:
        expanded |= parents[n]
    support[i] = expanded
print(f"Diseases with KG features: {len(support)}/{len(labels)} | evidence codes linked: {len(ev_node)}")


def kg_features(ev_lists):
    F = np.zeros((len(ev_lists), len(labels)), dtype=np.float32)
    for r, ev in enumerate(ev_lists):
        linked = {ev_node[t.split("_@_")[0]] for t in ev if ev_node.get(t.split("_@_")[0]) is not None}
        if not linked:
            continue
        for i, sup in support.items():
            F[r, i] = len(linked & sup) / len(linked)
    return F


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


t0 = time.time()
Xb_pool = base_features(list(pool["lim"]), pool)
Xb_te = base_features(list(test["lim"]), test)
K_pool = sparse.csr_matrix(kg_features(list(pool["lim"])))
K_te = sparse.csr_matrix(kg_features(list(test["lim"])))
Xk_pool = sparse.hstack([Xb_pool, K_pool]).tocsr()
Xk_te = sparse.hstack([Xb_te, K_te]).tocsr()
print(f"Features ready in {(time.time() - t0) / 60:.1f} min")


def evaluate(model, X_te):
    proba = np.zeros((len(y_te), len(labels)))
    proba[:, model.classes_] = model.predict_proba(X_te)
    pred = proba.argmax(1)
    top5 = np.argsort(-proba, axis=1)[:, :5]
    return (float(np.mean(pred == y_te)),
            float(np.mean([y_te[i] in top5[i] for i in range(len(y_te))])),
            f1_score(y_te, pred, average="macro"))


# ---------- 3. Learning curve: training size x seed x model ----------
rows = []
for size in SIZES:
    seeds = SEEDS if size < len(pool) else [1]
    for seed in seeds:
        idx = np.random.default_rng(seed).choice(len(pool), size=size, replace=False) if size < len(pool) else np.arange(len(pool))
        for name, Xtr, Xte in [("LR", Xb_pool, Xb_te), ("LR + KG features", Xk_pool, Xk_te)]:
            m = LogisticRegression(max_iter=500).fit(Xtr[idx], y_pool[idx])
            acc1, acc5, mf1 = evaluate(m, Xte)
            rows.append({"train_size": size, "seed": seed, "model": name,
                         "top1_accuracy": acc1, "top5_accuracy": acc5, "macro_f1": mf1})
            print(f"size={size:>6} seed={seed} {name:17s} top1={acc1:.4f} top5={acc5:.4f} macroF1={mf1:.4f}")

res = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
res.to_csv("results/kg_features_learning_curve.csv", index=False)

summary = res.groupby(["train_size", "model"])[["top1_accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
print("\nMean (and standard deviation) over seeds:")
print(summary.to_string())
gain = res.pivot_table(index=["train_size", "seed"], columns="model", values="top1_accuracy")
gain = (gain["LR + KG features"] - gain["LR"]).groupby("train_size").agg(["mean", "min", "max"]).round(4)
print("\nTop-1 accuracy gain from KG features (mean, min, max over seeds):")
print(gain.to_string())
print("\nSaved results/kg_features_learning_curve.csv")
