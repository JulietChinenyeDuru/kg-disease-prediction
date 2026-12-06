# I check which DDXPlus diseases exist in Hetionet and how many symptom links each one has
import json, re
import pandas as pd

nodes = pd.read_csv("data/raw/hetionet/nodes.tsv", sep="\t")
edges = pd.read_csv("data/raw/hetionet/edges.sif.gz", sep="\t")
print("Hetionet nodes:", len(nodes), "| edges:", len(edges))
dps = edges[edges["metaedge"] == "DpS"]
links = dps.groupby("source").size()
dis = nodes[nodes["kind"] == "Disease"].copy()
dis["doid"] = dis["id"].str.replace("Disease::", "", regex=False)
dis["links"] = dis["id"].map(links).fillna(0).astype(int)
print("Hetionet diseases:", len(dis), "| disease-symptom links:", len(dps))

# ICD-10 codes for each Disease Ontology term, from doid.obo
icd = {}
cur = None
for line in open("data/raw/ontologies/doid.obo", encoding="utf-8"):
    line = line.strip()
    if line.startswith("id: DOID:"):
        cur = line[4:]
    elif line.startswith("xref: ICD10CM:") and cur:
        icd.setdefault(line.split(":", 2)[2].upper(), set()).add(cur)

conds = json.load(open("data/raw/ddxplus/release_conditions.json", encoding="utf-8"))
doid_set = set(dis["doid"])
rows = []
for c in conds.values():
    name = c.get("cond-name-eng") or c.get("condition_name")
    codes = [x.strip().upper() for x in re.split(r"[,;/ ]+", str(c.get("icd10-id", ""))) if x.strip()]
    match = None
    for code in codes:
        for cand in (code, code.split(".")[0]):
            hits = icd.get(cand, set()) & doid_set
            if hits:
                match = sorted(hits)[0]
                break
        if match:
            break
    if not match:
        key = name.lower().split(" /")[0].split(" (")[0]
        h = dis[dis["name"].str.lower() == key]
        if len(h):
            match = h.iloc[0]["doid"]
    row = dis[dis["doid"] == match].iloc[0] if match else None
    rows.append({"ddxplus_disease": name, "hetionet_disease": row["name"] if row is not None else "",
                 "symptom_links": int(row["links"]) if row is not None else 0})

out = pd.DataFrame(rows).sort_values("symptom_links", ascending=False)
out.to_csv("results/hetionet_coverage.csv", index=False)
print(out.to_string(index=False))
print(f"\nDDXPlus diseases found in Hetionet: {(out['hetionet_disease'] != '').sum()} of {len(out)}")