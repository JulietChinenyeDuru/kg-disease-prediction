# I check which DDXPlus diseases exist in the Human Symptoms-Disease Network and how many symptom links each has
import glob
import pandas as pd

path = glob.glob("data/raw/hsdn/*.txt")[0]
hsdn = pd.read_csv(path, sep="\t")
print("Columns:", list(hsdn.columns))
print(hsdn.head(3).to_string(index=False))

# Find the disease column: the one that contains 'Asthma'
dcol = next(c for c in hsdn.columns if hsdn[c].astype(str).str.lower().eq("asthma").any())
links = hsdn.groupby(hsdn[dcol].astype(str).str.lower()).size()
print(f"\nDisease column: {dcol} | diseases: {len(links)} | links: {len(hsdn)}\n")

mesh = {
    "Acute dystonic reactions": ["Dystonia"],
    "Acute laryngitis": ["Laryngitis"],
    "Acute pulmonary edema": ["Pulmonary Edema"],
    "Allergic sinusitis": ["Rhinitis, Allergic, Seasonal", "Rhinitis, Allergic"],
    "Bronchiectasis": ["Bronchiectasis"],
    "Bronchiolitis": ["Bronchiolitis", "Bronchiolitis, Viral"],
    "Bronchospasm / acute asthma exacerbation": ["Asthma", "Bronchial Spasm"],
    "Chagas": ["Chagas Disease"],
    "Croup": ["Croup"],
    "Ebola": ["Hemorrhagic Fever, Ebola"],
    "Epiglottitis": ["Epiglottitis"],
    "Guillain-Barré syndrome": ["Guillain-Barre Syndrome"],
    "Myasthenia gravis": ["Myasthenia Gravis"],
    "Pancreatic neoplasm": ["Pancreatic Neoplasms"],
    "Possible NSTEMI / STEMI": ["Myocardial Infarction"],
    "Pulmonary embolism": ["Pulmonary Embolism"],
    "Pulmonary neoplasm": ["Lung Neoplasms"],
    "SLE": ["Lupus Erythematosus, Systemic"],
    "Sarcoidosis": ["Sarcoidosis", "Sarcoidosis, Pulmonary"],
    "Spontaneous pneumothorax": ["Pneumothorax"],
    "Unstable angina": ["Angina, Unstable"],
    "Viral pharyngitis": ["Pharyngitis"],
    "Acute COPD exacerbation / infection": ["Pulmonary Disease, Chronic Obstructive"],
    "Acute otitis media": ["Otitis Media"],
    "Acute rhinosinusitis": ["Sinusitis", "Rhinitis"],
    "Anaphylaxis": ["Anaphylaxis"],
    "Anemia": ["Anemia"],
    "Atrial fibrillation": ["Atrial Fibrillation"],
    "Boerhaave": ["Esophageal Perforation"],
    "Bronchitis": ["Bronchitis"],
    "Chronic rhinosinusitis": ["Sinusitis"],
    "Cluster headache": ["Cluster Headache"],
    "GERD": ["Gastroesophageal Reflux"],
    "HIV (initial infection)": ["HIV Infections", "Acquired Immunodeficiency Syndrome"],
    "Influenza": ["Influenza, Human"],
    "Inguinal hernia": ["Hernia, Inguinal"],
    "Larygospasm": ["Laryngismus"],
    "Localized edema": ["Angioedema", "Edema"],
    "Myocarditis": ["Myocarditis"],
    "PSVT": ["Tachycardia, Supraventricular", "Tachycardia, Paroxysmal"],
    "Panic attack": ["Panic Disorder"],
    "Pericarditis": ["Pericarditis"],
    "Pneumonia": ["Pneumonia"],
    "Scombroid food poisoning": ["Foodborne Diseases", "Food Poisoning"],
    "Spontaneous rib fracture": ["Rib Fractures"],
    "Stable angina": ["Angina, Stable", "Angina Pectoris"],
    "Tuberculosis": ["Tuberculosis", "Tuberculosis, Pulmonary"],
    "URTI": ["Respiratory Tract Infections", "Common Cold"],
    "Whooping cough": ["Whooping Cough"],
}

rows = []
for ddx, names in mesh.items():
    hit = next((n for n in names if n.lower() in links.index), "")
    rows.append({"ddxplus_disease": ddx, "hsdn_disease": hit, "symptom_links": int(links.get(hit.lower(), 0)) if hit else 0})

out = pd.DataFrame(rows).sort_values("symptom_links", ascending=False)
out.to_csv("results/hsdn_coverage.csv", index=False)
print(out.to_string(index=False))
print(f"\nDDXPlus diseases found in HSDN: {(out['hsdn_disease'] != '').sum()} of {len(out)}")
print("Median symptom links per found disease:", out.loc[out["hsdn_disease"] != "", "symptom_links"].median())