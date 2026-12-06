# I apply the last four disease decisions, check the phenotype-only conditions exist in PrimeKG, and print the final summary
import pandas as pd

kg = pd.read_csv("data/raw/primekg/kg.csv", usecols=["x_id", "x_type", "x_name"], low_memory=False)
nodes = kg.drop_duplicates("x_id")
dis = nodes[nodes["x_type"] == "disease"].copy()
phe = nodes[nodes["x_type"] == "effect/phenotype"].copy()
dis["lname"] = dis["x_name"].str.lower()
phe["lname"] = phe["x_name"].str.lower()
m = pd.read_csv("mappings/ddxplus_disease_to_primekg.csv", dtype=str).fillna("")


def row(start):
    return m.index[m["ddxplus_disease"].str.startswith(start)][0]


hit = dis[dis["lname"] == "coronary artery disease"]
i = row("Stable angina")
if len(hit):
    m.loc[i, ["primekg_id", "primekg_name", "method", "check"]] = [str(hit.iloc[0]["x_id"]), hit.iloc[0]["x_name"], "manual correction", "MANUAL"]
    print("SET   Stable angina -> coronary artery disease")
else:
    print("MISS  coronary artery disease not found")

for start in ["Inguinal hernia", "PSVT", "Larygospasm"]:
    i = row(start)
    m.loc[i, ["primekg_id", "primekg_name", "method", "check"]] = ["", "", "no matching disease node; link via phenotype", "PHENOTYPE ONLY"]
    print(f"SET   {start} -> PHENOTYPE ONLY")

print("\nPhenotype nodes in PrimeKG for the phenotype-only conditions:")
for label, word in [("Inguinal hernia", "inguinal hernia"), ("PSVT", "supraventricular tachycardia"),
                    ("Larygospasm", "laryngospasm"), ("Localized edema", "edema"), ("Scombroid", "flushing")]:
    found = phe[phe["lname"].str.contains(word, regex=False)]["x_name"].head(5).tolist()
    print(f"  {label:16s}: {found if found else 'none found'}")

m.to_csv("mappings/ddxplus_disease_to_primekg.csv", index=False)
print("\nFinal mapping summary:")
print(m["check"].value_counts().to_string())
print("Diseases linked to a PrimeKG disease node:", (m["primekg_id"] != "").sum(), "of", len(m))