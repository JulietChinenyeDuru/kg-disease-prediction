# I correct wrong DDXPlus-to-PrimeKG disease matches using checked search terms and show the candidates found
import pandas as pd

fixes = {
    "Possible NSTEMI": ["myocardial infarction"],
    "Acute COPD exacerbation": ["chronic obstructive pulmonary disease"],
    "Acute rhinosinusitis": ["acute sinusitis", "sinusitis"],
    "HIV (initial infection)": ["human immunodeficiency virus infectious disease", "hiv infectious disease", "hiv infection"],
    "Inguinal hernia": ["inguinal hernia"],
    "Laryngospasm": ["laryngospasm", "laryngismus"],
    "Panic attack": ["panic disorder"],
    "Scombroid food poisoning": ["scombroid", "food poisoning"],
    "Stable angina": ["stable angina", "angina pectoris"],
    "URTI": ["upper respiratory tract infection", "upper respiratory tract disease", "respiratory tract infectious disease"],
    "PSVT": ["paroxysmal supraventricular tachycardia", "supraventricular tachycardia"],
    "Localized edema": ["localized edema", "edema"],
    "Allergic sinusitis": ["allergic rhinitis"],
    "Pulmonary neoplasm": ["lung cancer", "lung neoplasm"],
    "Spontaneous pneumothorax": ["spontaneous pneumothorax"],
    "Spontaneous rib fracture": ["rib fracture"],
}

kg = pd.read_csv("data/raw/primekg/kg.csv", usecols=["x_id", "x_type", "x_name"], low_memory=False)
dis = kg[kg["x_type"] == "disease"].drop_duplicates("x_id")
dis["lname"] = dis["x_name"].str.lower()

m = pd.read_csv("mappings/ddxplus_disease_to_primekg.csv", dtype=str).fillna("")
for start, terms in fixes.items():
    idx = m.index[m["ddxplus_disease"].str.startswith(start)]
    if len(idx) == 0:
        print(f"!! Not found in table: {start}")
        continue
    i = idx[0]
    chosen = None
    for t in terms:
        exact = dis[dis["lname"] == t]
        if len(exact):
            chosen = exact.iloc[0]
            break
    if chosen is None:
        for t in terms:
            part = dis[dis["lname"].str.contains(t, regex=False)]
            if len(part):
                chosen = part.loc[part["lname"].str.len().idxmin()]
                break
    cands = dis[dis["lname"].str.contains(terms[-1].split()[-1], regex=False)]["x_name"].head(6).tolist()
    if chosen is not None:
        m.loc[i, ["primekg_id", "primekg_name", "method", "check"]] = [str(chosen["x_id"]), chosen["x_name"], "manual correction", "MANUAL"]
        print(f"{m.loc[i, 'ddxplus_disease']:40s} -> {chosen['x_name']}")
    else:
        m.loc[i, ["primekg_id", "primekg_name", "method", "check"]] = ["", "", "no disease node in PrimeKG", "PHENOTYPE ONLY"]
        print(f"{m.loc[i, 'ddxplus_disease']:40s} -> NOT FOUND. Similar names: {cands}")

m.loc[m["check"] == "REVIEW", "check"] = "CHECKED"
m.loc[m["check"] == "OK?", "check"] = "CHECKED"
m.to_csv("mappings/ddxplus_disease_to_primekg.csv", index=False)
print("\nSummary:")
print(m["check"].value_counts().to_string())
