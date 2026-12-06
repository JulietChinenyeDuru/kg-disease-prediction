# I test how well each knowledge graph alone, with no training, predicts the DDXPlus disease from a patient's symptoms
import ast, glob, os
from collections import defaultdict
import numpy as np
import pandas as pd

test = pd.read_csv("data/raw/ddxplus/release_test_patients.zip")
test["ev"] = test["EVIDENCES"].apply(ast.literal_eval)
labels = sorted(test["PATHOLOGY"].unique())
y = test["PATHOLOGY"].map({l: i for i, l in enumerate(labels)}).values
codes = [sorted({t.split("_@_")[0] for t in ev}) for ev in test["ev"]]

# HSDN: disease score = sum of literature weights of the patient's mapped symptoms
hsdn = pd.read_csv(glob.glob("data/raw/hsdn/*.txt")[0], sep="\t")
scol = next(c for c in hsdn.columns if "symptom" in c.lower())
dcol = next(c for c in hsdn.columns if "disease" in c.lower())
wcol = next((c for c in hsdn.columns if "tfidf" in c.lower().replace("-", "").replace(" ", "")), hsdn.columns[-1])
w = defaultdict(dict)
for s, d, v in zip(hsdn[scol], hsdn[dcol], pd.to_numeric(hsdn[wcol], errors="coerce").fillna(0)):
    w[d.lower()][s] = v
cov = pd.read_csv("results/hsdn_coverage.csv").fillna("")
dis_h = dict(zip(cov["ddxplus_disease"], cov["hsdn_disease"].str.lower()))
em = pd.read_csv("mappings/ddxplus_evidence_to_hsdn.csv")
ev_h = {c: s.split(";") for c, s in zip(em["evidence_code"], em["hsdn_symptoms"])}

# PrimeKG: disease score = number of the patient's linked symptoms that the disease node is connected to
nodes = pd.read_csv("data/processed/kg_nodes.csv", dtype=str)
edges = pd.read_csv("data/processed/kg_edges.csv")
key = {(t, i): int(n) for n, t, i in zip(nodes["node_idx"], nodes["node_type"], nodes["primekg_id"])}
nb = defaultdict(set)
for s, d, r in zip(edges["src"], edges["dst"], edges["relation"]):
    if r != "disease_phenotype_negative":
        nb[s].add(d)
        nb[d].add(s)
dm = pd.read_csv("mappings/ddxplus_disease_to_primekg.csv", dtype=str).fillna("")
dis_p = {r["ddxplus_disease"]: key.get(("disease", r["primekg_id"])) for _, r in dm.iterrows() if r["primekg_id"]}
ep = pd.read_csv("mappings/ddxplus_evidence_to_primekg.csv", dtype=str).fillna("")
ev_p = {r["evidence_code"]: key.get(("disease" if r["node_type"] == "disease" else "effect/phenotype", r["primekg_id"]))
        for _, r in ep.iterrows() if r["primekg_id"]}

rng = np.random.default_rng(0)
S_h = np.zeros((len(test), len(labels)))
S_p = np.zeros((len(test), len(labels)))
for r, cs in enumerate(codes):
    hs = {s for c in cs for s in ev_h.get(c, [])}
    ps = {ev_p[c] for c in cs if ev_p.get(c) is not None}
    for i, lab in enumerate(labels):
        wd = w.get(dis_h.get(lab, ""), {})
        S_h[r, i] = sum(wd.get(s, 0) for s in hs)
        dn = dis_p.get(lab)
        S_p[r, i] = len(ps & (nb[dn] | {dn})) if dn is not None else 0
S_h += rng.random(S_h.shape) * 1e-9
S_p += rng.random(S_p.shape) * 1e-9


def acc(S, k):
    top = np.argsort(-S, axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


rows = [{"knowledge_source": "Random guess", "top1": round(1 / len(labels), 4), "top5": round(5 / len(labels), 4)},
        {"knowledge_source": "Most common disease", "top1": round(float(np.mean(y == np.bincount(y).argmax())), 4), "top5": None},
        {"knowledge_source": "PrimeKG (no training)", "top1": round(acc(S_p, 1), 4), "top5": round(acc(S_p, 5), 4)},
        {"knowledge_source": "HSDN (no training)", "top1": round(acc(S_h, 1), 4), "top5": round(acc(S_h, 5), 4)}]
out = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
out.to_csv("results/zero_shot_knowledge.csv", index=False)
print("Zero-shot diagnosis on the DDXPlus test set (full evidence, no training):")
print(out.to_string(index=False))
