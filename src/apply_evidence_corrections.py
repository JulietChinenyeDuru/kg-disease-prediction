# I apply the checked corrections to the DDXPlus symptom mapping and link each one to an HPO phenotype that exists in PrimeKG
import re
import pandas as pd

m = pd.read_csv("mappings/ddxplus_evidence_to_primekg.csv", dtype=str).fillna("")
c = pd.read_csv("mappings/evidence_corrections.csv", dtype=str).fillna("")

# Read every HPO label and synonym (all synonym types)
label_to_hpo = {}
cur_id, obsolete, labels = None, False, []


def store():
    if cur_id and not obsolete:
        for lab in labels:
            label_to_hpo.setdefault(lab.lower(), cur_id)


for line in open("data/raw/ontologies/hp.obo", encoding="utf-8"):
    line = line.rstrip("\n")
    if line.startswith("["):
        store()
        cur_id, obsolete, labels = None, False, []
        continue
    if line.startswith("id: HP:"):
        cur_id = line[4:]
    elif line.startswith("name: "):
        labels.insert(0, line[6:])
    elif line.startswith("synonym: "):
        mm = re.match(r'synonym: "(.*)"', line)
        if mm:
            labels.append(mm.group(1))
    elif line.startswith("is_obsolete: true"):
        obsolete = True
store()

kg = pd.read_csv("data/raw/primekg/kg.csv", usecols=["x_id", "x_type", "x_name"], low_memory=False)
phe = kg[kg["x_type"] == "effect/phenotype"].drop_duplicates("x_id")
pk = dict(zip(phe["x_id"].astype(str), phe["x_name"]))

missing = []
for _, r in c.iterrows():
    i = m.index[m["evidence_code"] == r["evidence_code"]][0]
    if r["decision"] == "KEEP":
        m.loc[i, "check"] = "CHECKED"
    elif r["decision"] == "NONE":
        m.loc[i, ["hpo_id", "primekg_id", "primekg_name", "check"]] = ["", "", "", "NOT A PHENOTYPE"]
    else:
        done = False
        for lab in r["target_labels"].split(";"):
            hid = label_to_hpo.get(lab.strip().lower())
            if hid:
                num = str(int(hid.split(":")[1]))
                if num in pk:
                    m.loc[i, ["hpo_id", "primekg_id", "primekg_name", "check"]] = [hid, num, pk[num], "MANUAL"]
                    done = True
                    break
        if not done:
            m.loc[i, ["hpo_id", "primekg_id", "primekg_name", "check"]] = ["", "", "", "NOT FOUND"]
            missing.append(f"{r['evidence_code']}: {r['target_labels']}")
    m.loc[i, "note"] = r["reason"]

m.to_csv("mappings/ddxplus_evidence_to_primekg.csv", index=False)
print("Final symptom mapping:")
print(pd.crosstab(m["type"], m["check"]).to_string())
linked = (m["primekg_id"] != "").sum()
print(f"\nLinked to a PrimeKG phenotype: {linked} of {len(m)}")
if missing:
    print("\nLabels not found in HPO or PrimeKG (send me these):")
    print("\n".join(missing))
