# I load DDXPlus and PrimeKG and print the key counts for my methods section
import json, ast
import pandas as pd

ddx = "data/raw/ddxplus/"

train = pd.read_csv(ddx + "release_train_patients.zip")
val = pd.read_csv(ddx + "release_validate_patients.zip")
test = pd.read_csv(ddx + "release_test_patients.zip")
print("Patients train/val/test:", len(train), len(val), len(test))
print("Columns:", list(train.columns))

evidences = json.load(open(ddx + "release_evidences.json", encoding="utf-8"))
history = [k for k, v in evidences.items() if v.get("is_antecedent")]
symptoms = [k for k, v in evidences.items() if not v.get("is_antecedent")]
print("Symptoms:", len(symptoms), "| History items:", len(history))

conditions = json.load(open(ddx + "release_conditions.json", encoding="utf-8"))
print("Diseases:", len(conditions))
print(train["PATHOLOGY"].value_counts().head(10))

train["n_evidence"] = train["EVIDENCES"].apply(lambda s: len(ast.literal_eval(s)))
print("Evidence items per patient (median):", train["n_evidence"].median())
print("Age (median):", train["AGE"].median(), "| Sex:", train["SEX"].value_counts().to_dict())

kg = pd.read_csv("data/raw/primekg/kg.csv", low_memory=False)
print("PrimeKG edges:", len(kg))
print(kg["relation"].value_counts())
nodes = pd.concat([kg[["x_id", "x_type"]].set_axis(["id", "type"], axis=1),
                   kg[["y_id", "y_type"]].set_axis(["id", "type"], axis=1)]).drop_duplicates()
print(nodes["type"].value_counts())
