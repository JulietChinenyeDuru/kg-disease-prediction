# I build the clinical knowledge graph around my DDXPlus diseases and symptoms from PrimeKG and save it as nodes and edges
import os
import pandas as pd

KEEP_RELATIONS = ["disease_phenotype_positive", "disease_phenotype_negative", "disease_disease", "phenotype_phenotype"]
KEEP_TYPES = ["disease", "effect/phenotype"]

kg = pd.read_csv("data/raw/primekg/kg.csv", dtype=str,
                 usecols=["relation", "x_id", "x_type", "x_name", "y_id", "y_type", "y_name"])
kg = kg[kg["relation"].isin(KEEP_RELATIONS)]
print("Clinical edges in PrimeKG:", len(kg))

dmap = pd.read_csv("mappings/ddxplus_disease_to_primekg.csv", dtype=str).fillna("")
emap = pd.read_csv("mappings/ddxplus_evidence_to_primekg.csv", dtype=str).fillna("")
seeds = set()
for pid in dmap["primekg_id"]:
    if pid:
        seeds.add(("disease", pid))
for pid, nt in zip(emap["primekg_id"], emap["node_type"]):
    if pid:
        seeds.add(("disease" if nt == "disease" else "effect/phenotype", pid))
print("Seed nodes (my diseases and symptoms):", len(seeds))

kg["x_key"] = list(zip(kg["x_type"], kg["x_id"]))
kg["y_key"] = list(zip(kg["y_type"], kg["y_id"]))
touch = kg["x_key"].isin(seeds) | kg["y_key"].isin(seeds)
neigh = set(kg.loc[touch, "x_key"]) | set(kg.loc[touch, "y_key"])
neigh = {k for k in neigh if k[0] in KEEP_TYPES}
keep_nodes = seeds | neigh
sub = kg[kg["x_key"].isin(keep_nodes) & kg["y_key"].isin(keep_nodes)].copy()

a = sub[["x_key", "y_key"]].astype(str).min(axis=1)
b = sub[["x_key", "y_key"]].astype(str).max(axis=1)
sub["pair"] = a + "|" + b + "|" + sub["relation"]
sub = sub.drop_duplicates("pair")

names = {}
for k, n in zip(sub["x_key"], sub["x_name"]):
    names[k] = n
for k, n in zip(sub["y_key"], sub["y_name"]):
    names[k] = n
node_list = sorted(names.keys())
idx = {k: i for i, k in enumerate(node_list)}

nodes = pd.DataFrame({
    "node_idx": range(len(node_list)),
    "node_type": [k[0] for k in node_list],
    "primekg_id": [k[1] for k in node_list],
    "name": [names[k] for k in node_list],
    "is_seed": [k in seeds for k in node_list],
})
edges = pd.DataFrame({
    "src": [idx[k] for k in sub["x_key"]],
    "dst": [idx[k] for k in sub["y_key"]],
    "relation": sub["relation"].values,
})

os.makedirs("data/processed", exist_ok=True)
nodes.to_csv("data/processed/kg_nodes.csv", index=False)
edges.to_csv("data/processed/kg_edges.csv", index=False)

missing = [k for k in seeds if k not in idx]
print("\nKnowledge graph built")
print("Nodes:", len(nodes))
print(nodes["node_type"].value_counts().to_string())
print("\nEdges:", len(edges))
print(edges["relation"].value_counts().to_string())
print(f"\nSeeds present in graph: {len(seeds) - len(missing)} of {len(seeds)}")
if missing:
    print("Seeds with no clinical edges:", missing[:10])