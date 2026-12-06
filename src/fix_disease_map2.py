# I set the clear disease matches by exact PrimeKG name and list candidates for the uncertain ones
import pandas as pd

kg = pd.read_csv("data/raw/primekg/kg.csv", usecols=["x_id", "x_type", "x_name"], low_memory=False)
dis = kg[kg["x_type"] == "disease"].drop_duplicates("x_id")
dis["lname"] = dis["x_name"].str.lower()
m = pd.read_csv("mappings/ddxplus_disease_to_primekg.csv", dtype=str).fillna("")


def set_exact(start, pk_name):
    i = m.index[m["ddxplus_disease"].str.startswith(start)][0]
    hit = dis[dis["lname"] == pk_name.lower()]
    if len(hit):
        m.loc[i, ["primekg_id", "primekg_name", "method", "check"]] = [str(hit.iloc[0]["x_id"]), hit.iloc[0]["x_name"], "manual correction", "MANUAL"]
        print(f"SET   {m.loc[i, 'ddxplus_disease']:30s} -> {hit.iloc[0]['x_name']}")
    else:
        print(f"MISS  {start}: no PrimeKG disease named '{pk_name}'")


def set_phenotype_only(start):
    i = m.index[m["ddxplus_disease"].str.startswith(start)][0]
    m.loc[i, ["primekg_id", "primekg_name", "method", "check"]] = ["", "", "no matching disease node; link via phenotype", "PHENOTYPE ONLY"]
    print(f"SET   {m.loc[i, 'ddxplus_disease']:30s} -> PHENOTYPE ONLY")


set_exact("Spontaneous pneumothorax", "pneumothorax (disease)")
set_exact("Spontaneous rib fracture", "bone fracture")
set_phenotype_only("Localized edema")
set_phenotype_only("Scombroid food poisoning")

print("\nCandidates for the uncertain diseases:")
searches = {
    "Inguinal hernia": ["inguinal"],
    "Stable angina": ["angina"],
    "PSVT": ["supraventricular", "paroxysmal tachycardia"],
    "Larygospasm": ["laryng"],
}
for label, words in searches.items():
    found = dis[dis["lname"].apply(lambda s: any(w in s for w in words)) & ~dis["lname"].str.startswith("obsolete")]
    print(f"\n{label}:")
    for n in found["x_name"].head(12):
        print("   ", n)

m.to_csv("mappings/ddxplus_disease_to_primekg.csv", index=False)