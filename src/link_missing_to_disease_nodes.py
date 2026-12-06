# I link the symptom items that PrimeKG stores as disease nodes to those disease nodes, and list candidates for any still missing
import pandas as pd

targets = {
    "E_102": ["hypertensive disorder", "hypertension"],
    "E_104": ["hypertensive disorder", "hypertension"],
    "E_107": ["stroke disorder", "stroke", "cerebrovascular disorder"],
    "E_69": ["diabetes mellitus"],
    "E_98": ["hiatus hernia (disease)", "hiatus hernia"],
    "E_3": ["pericarditis (disease)", "pericarditis"],
    "E_171": ["depersonalization disorder", "depersonalization-derealization disorder"],
    "E_101": ["asthma"],
    "E_124": ["asthma"],
    "E_46": ["asthma"],
    "E_186": ["obstructive sleep apnea syndrome", "obstructive sleep apnea"],
    "E_23": ["sleep apnea syndrome", "sleep apnea"],
    "E_24": ["anemia (disease)", "anemia"],
    "E_34": ["cancer", "neoplasm"],
    "E_37": ["cancer", "neoplasm"],
    "E_129": ["rash", "skin disease"],
    "E_163": ["vaginal discharge", "vaginitis"],
    "E_172": ["ptosis (disease)", "blepharoptosis", "ptosis"],
    "E_192": ["torticollis"],
    "E_51": ["diarrheal disease", "diarrhea"],
}

kg = pd.read_csv("data/raw/primekg/kg.csv", usecols=["x_id", "x_type", "x_name"], low_memory=False)
dis = kg[kg["x_type"] == "disease"].drop_duplicates("x_id").copy()
dis["lname"] = dis["x_name"].str.lower()
m = pd.read_csv("mappings/ddxplus_evidence_to_primekg.csv", dtype=str).fillna("")
if "node_type" not in m.columns:
    m["node_type"] = m["primekg_id"].apply(lambda x: "phenotype" if x else "")

for code, names in targets.items():
    i = m.index[m["evidence_code"] == code][0]
    hit = None
    for n in names:
        h = dis[dis["lname"] == n]
        if len(h):
            hit = h.iloc[0]
            break
    if hit is not None:
        m.loc[i, ["primekg_id", "primekg_name", "check", "node_type"]] = [str(hit["x_id"]), hit["x_name"], "MANUAL", "disease"]
        print(f"LINKED  {code:6s} -> disease node: {hit['x_name']}")
    else:
        word = names[-1].split()[0]
        cands = dis[dis["lname"].str.contains(word, regex=False)]["x_name"].head(6).tolist()
        print(f"MISSING {code:6s} {names[0]}  | similar: {cands}")

m.to_csv("mappings/ddxplus_evidence_to_primekg.csv", index=False)
print("\nLinked to PrimeKG:", (m["primekg_id"] != "").sum(), "of", len(m))
print(m["node_type"].value_counts().to_string())