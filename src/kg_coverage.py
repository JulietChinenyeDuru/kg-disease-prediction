# I measure how many of each DDXPlus disease's own symptoms PrimeKG links to that disease
import json
from collections import defaultdict
import pandas as pd

conds = json.load(open("data/raw/ddxplus/release_conditions.json", encoding="utf-8"))
nodes = pd.read_csv("data/processed/kg_nodes.csv", dtype=str)
edges = pd.read_csv("data/processed/kg_edges.csv")
node_key = {(t, i): int(n) for n, t, i in zip(nodes["node_idx"], nodes["node_type"], nodes["primekg_id"])}

nb = defaultdict(set)
for s, d, r in zip(edges["src"], edges["dst"], edges["relation"]):
    if r != "disease_phenotype_negative":
        nb[s].add(d)
        nb[d].add(s)
par = defaultdict(set)
for s, d, r in zip(edges["src"], edges["dst"], edges["relation"]):
    if r == "phenotype_phenotype":
        par[s].add(d)
        par[d].add(s)

dmap = pd.read_csv("mappings/ddxplus_disease_to_primekg.csv", dtype=str).fillna("")
emap = pd.read_csv("mappings/ddxplus_evidence_to_primekg.csv", dtype=str).fillna("")
dis_node = {r["ddxplus_disease"]: node_key.get(("disease", r["primekg_id"])) for _, r in dmap.iterrows() if r["primekg_id"]}
ev_node = {}
for _, r in emap.iterrows():
    if r["primekg_id"]:
        nt = "disease" if r["node_type"] == "disease" else "effect/phenotype"
        ev_node[r["evidence_code"]] = node_key.get((nt, r["primekg_id"]))

rows = []
for c in conds.values():
    name = c.get("cond-name-eng") or c.get("condition_name")
    codes = list(c.get("symptoms", {}).keys()) + list(c.get("antecedents", {}).keys())
    linked = [ev_node[k] for k in codes if ev_node.get(k) is not None]
    dn = dis_node.get(name)
    if dn is None:
        rows.append({"disease": name, "ddxplus_items": len(codes), "linked_items": len(linked), "kg_supported": None, "coverage_%": None})
        continue
    sup = nb[dn] | {dn}
    for n in list(sup):
        sup |= par[n]
    hit = sum(1 for n in linked if n in sup)
    rows.append({"disease": name, "ddxplus_items": len(codes), "linked_items": len(linked), "kg_supported": hit,
                 "coverage_%": round(100 * hit / len(linked), 1) if linked else None})

df = pd.DataFrame(rows).sort_values("coverage_%")
df.to_csv("results/kg_coverage.csv", index=False)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
print("\nMedian coverage across diseases (%):", df["coverage_%"].median())
print("Diseases with zero coverage:", int((df["coverage_%"] == 0).sum()))