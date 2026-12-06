# I train KG-SymHx with and without the knowledge graph on DDXPlus in three settings and save the results
import ast, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

torch.manual_seed(42)
RNG = np.random.default_rng(42)
DDX = "data/raw/ddxplus/"
DIM = 128
BATCH = 512

# ---------- 1. Patients (same sampling and limiting as baselines.py, so test sets match) ----------
train = pd.read_csv(DDX + "release_train_patients.zip").sample(200_000, random_state=42)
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
y_tr_all = train["PATHOLOGY"].map(lab_idx).values
y_te = test["PATHOLOGY"].map(lab_idx).values

full_tr, full_te = list(train["ev"]), list(test["ev"])
lim_tr = [limit(e, i) for e, i in zip(train["ev"], train["INITIAL_EVIDENCE"])]
lim_te = [limit(e, i) for e, i in zip(test["ev"], test["INITIAL_EVIDENCE"])]


def to_matrix(ev_lists):
    rows, cols = [], []
    for r, ev in enumerate(ev_lists):
        for t in ev:
            if t in vocab:
                rows.append(r)
                cols.append(vocab[t])
    X = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(ev_lists), len(vocab)))
    counts = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1)
    return sparse.diags(1.0 / counts).dot(X).tocsr().astype(np.float32), X


def demo(df):
    return np.column_stack([df["AGE"].values / 100.0, (df["SEX"] == "F").astype(float).values]).astype(np.float32)


demo_tr_all, demo_te = demo(train), demo(test)

# ---------- 2. Knowledge graph ----------
nodes = pd.read_csv("data/processed/kg_nodes.csv", dtype=str)
edges = pd.read_csv("data/processed/kg_edges.csv")
N = len(nodes)
node_key = {(t, i): int(n) for n, t, i in zip(nodes["node_idx"], nodes["node_type"], nodes["primekg_id"])}
relations = sorted(edges["relation"].unique())


def norm_adj(src, dst):
    s = np.concatenate([src, dst])
    d = np.concatenate([dst, src])
    deg = np.bincount(s, minlength=N).astype(np.float32)
    vals = 1.0 / np.maximum(deg[s], 1)
    return torch.sparse_coo_tensor(np.vstack([s, d]), vals, (N, N)).coalesce()


adjs = [norm_adj(g["src"].values, g["dst"].values) for _, g in edges.groupby("relation")]

dmap = pd.read_csv("mappings/ddxplus_disease_to_primekg.csv", dtype=str).fillna("")
emap = pd.read_csv("mappings/ddxplus_evidence_to_primekg.csv", dtype=str).fillna("")
dis_node = {r["ddxplus_disease"]: node_key.get(("disease", r["primekg_id"])) for _, r in dmap.iterrows() if r["primekg_id"]}
ev_node = {}
for _, r in emap.iterrows():
    if r["primekg_id"]:
        ntype = "disease" if r["node_type"] == "disease" else "effect/phenotype"
        ev_node[r["evidence_code"]] = node_key.get((ntype, r["primekg_id"]))

t_rows, t_cols = [], []
for tok, i in vocab.items():
    n = ev_node.get(tok.split("_@_")[0])
    if n is not None:
        t_rows.append(i)
        t_cols.append(n)
T = torch.sparse_coo_tensor([t_rows, t_cols], np.ones(len(t_rows), dtype=np.float32), (len(vocab), N)).coalesce()
d_rows, d_cols = [], []
for lab, i in lab_idx.items():
    n = dis_node.get(lab)
    if n is not None:
        d_rows.append(i)
        d_cols.append(n)
D = torch.sparse_coo_tensor([d_rows, d_cols], np.ones(len(d_rows), dtype=np.float32), (len(labels), N)).coalesce()
print(f"Graph: {N} nodes, {len(edges)} edges | tokens linked to KG: {len(set(t_rows))}/{len(vocab)} | diseases linked: {len(d_rows)}/{len(labels)}")


# ---------- 3. Model ----------
class KGEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N, DIM)
        self.self_lin = nn.ModuleList([nn.Linear(DIM, DIM) for _ in range(2)])
        self.rel_lin = nn.ModuleList([nn.ModuleList([nn.Linear(DIM, DIM, bias=False) for _ in adjs]) for _ in range(2)])

    def forward(self):
        h = self.emb.weight
        for layer in range(2):
            out = self.self_lin[layer](h)
            for a, lin in zip(adjs, self.rel_lin[layer]):
                out = out + torch.sparse.mm(a, lin(h))
            h = F.dropout(F.relu(out), 0.2, self.training)
        return h


class KGSymHx(nn.Module):
    def __init__(self, use_kg):
        super().__init__()
        self.use_kg = use_kg
        self.tok = nn.Embedding(len(vocab), DIM)
        self.cls = nn.Embedding(len(labels), DIM)
        self.kg = KGEncoder() if use_kg else None
        self.mlp = nn.Sequential(nn.Linear(DIM + 2, DIM), nn.ReLU(), nn.Dropout(0.2), nn.Linear(DIM, DIM))

    def forward(self, xb, db):
        tok, cls = self.tok.weight, self.cls.weight
        if self.use_kg:
            h = self.kg()
            tok = tok + torch.sparse.mm(T, h)
            cls = cls + torch.sparse.mm(D, h)
        p = self.mlp(torch.cat([torch.sparse.mm(xb, tok), db], dim=1))
        return p @ cls.T


def to_torch(m):
    m = m.tocoo()
    return torch.sparse_coo_tensor(np.vstack([m.row, m.col]), m.data, m.shape).coalesce()


def train_eval(Xn_tr, y_tr, d_tr, Xn_te, use_kg):
    model = KGSymHx(use_kg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    n = Xn_tr.shape[0]
    epochs = min(40, max(5, 1_000_000 // n))
    for ep in range(epochs):
        model.train()
        order = np.random.default_rng(ep).permutation(n)
        for s in range(0, n, BATCH):
            b = order[s:s + BATCH]
            logits = model(to_torch(Xn_tr[b]), torch.from_numpy(d_tr[b]))
            loss = F.cross_entropy(logits, torch.from_numpy(y_tr[b]).long())
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, Xn_te.shape[0], 4096):
            outs.append(torch.softmax(model(to_torch(Xn_te[s:s + 4096]), torch.from_numpy(demo_te[s:s + 4096])), 1).numpy())
    return np.vstack(outs), epochs


def scores(proba):
    top5 = np.argsort(-proba, axis=1)[:, :5]
    pred = proba.argmax(1)
    return {
        "top1_accuracy": round(float(np.mean(pred == y_te)), 4),
        "top5_accuracy": round(float(np.mean([y_te[i] in top5[i] for i in range(len(y_te))])), 4),
        "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
    }


# ---------- 4. Experiments ----------
settings = {
    "full": (full_tr, full_te, slice(None)),
    "limited": (lim_tr, lim_te, slice(None)),
    "limited_5k_train": (lim_tr, lim_te, slice(0, 5000)),
}
results = []
for setting, (ev_tr, ev_te, sl) in settings.items():
    Xn_tr, X_tr_raw = to_matrix(ev_tr)
    Xn_te, X_te_raw = to_matrix(ev_te)
    Xn_tr, X_tr_raw, y_tr, d_tr = Xn_tr[sl], X_tr_raw[sl], y_tr_all[sl], demo_tr_all[sl]
    if setting == "limited_5k_train":
        t0 = time.time()
        Xb_tr = sparse.hstack([X_tr_raw, sparse.csr_matrix(d_tr)]).tocsr()
        Xb_te = sparse.hstack([X_te_raw, sparse.csr_matrix(demo_te)]).tocsr()
        lr = LogisticRegression(max_iter=300).fit(Xb_tr, y_tr)
        proba = np.zeros((len(y_te), len(labels)))
        proba[:, lr.classes_] = lr.predict_proba(Xb_te)
        row = {"setting": setting, "model": "LogisticRegression", **scores(proba), "minutes": round((time.time() - t0) / 60, 1)}
        results.append(row)
        print(row)
    for use_kg in (False, True):
        t0 = time.time()
        proba, epochs = train_eval(Xn_tr, y_tr, d_tr, Xn_te, use_kg)
        name = "KG-SymHx" if use_kg else "KG-SymHx without KG (ablation)"
        row = {"setting": setting, "model": name, **scores(proba), "epochs": epochs, "minutes": round((time.time() - t0) / 60, 1)}
        results.append(row)
        print(row)

os.makedirs("results", exist_ok=True)
pd.DataFrame(results).to_csv("results/kgsymhx.csv", index=False)
print("\nSaved results/kgsymhx.csv")
print(pd.DataFrame(results)[["setting", "model", "top1_accuracy", "top5_accuracy", "macro_f1"]].to_string(index=False))
