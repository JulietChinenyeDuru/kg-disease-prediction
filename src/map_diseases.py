# I match each DDXPlus disease to PrimeKG using ICD-10 codes through MONDO, then by name, and save a table to check
import json, re, difflib
import pandas as pd

conds = json.load(open("data/raw/ddxplus/release_conditions.json", encoding="utf-8"))
first = next(iter(conds.values()))
print("Fields in each DDXPlus disease:", list(first.keys()))

# 1. Read MONDO: names, exact synonyms and ICD-10 cross-references
mondo, cur = {}, None
for line in open("data/raw/ontologies/mondo.obo", encoding="utf-8"):
    line = line.rstrip("\n")
    if line == "[Term]":
        cur = {"id": None, "name": "", "syns": [], "icd": [], "obsolete": False}
        continue
    if line.startswith("["):
        cur = None
        continue
    if cur is None:
        continue
    if line.startswith("id: MONDO:"):
        cur["id"] = line[4:]
        mondo[cur["id"]] = cur
    elif line.startswith("name: "):
        cur["name"] = line[6:]
    elif line.startswith("synonym: ") and " EXACT" in line:
        m = re.match(r'synonym: "(.*)" EXACT', line)
        if m:
            cur["syns"].append(m.group(1))
    elif line.startswith("xref: ICD10"):
        cur["icd"].append(line.split()[1].split(":", 1)[1].upper())
    elif line.startswith("is_obsolete: true"):
        cur["obsolete"] = True

icd_to_mondo, name_to_mondo = {}, {}
for mid, t in mondo.items():
    if t["obsolete"]:
        continue
    for code in t["icd"]:
        icd_to_mondo.setdefault(code, set()).add(mid)
    for n in [t["name"]] + t["syns"]:
        name_to_mondo.setdefault(n.lower(), mid)
print("MONDO terms:", len(mondo), "| with ICD-10 links:", sum(1 for t in mondo.values() if t["icd"]))

# 2. Read PrimeKG disease nodes (grouped nodes join several MONDO numbers with "_")
kg = pd.read_csv("data/raw/primekg/kg.csv", usecols=["x_id", "x_type", "x_name"], low_memory=False)
dis = kg[kg["x_type"] == "disease"].drop_duplicates("x_id")
mondo_num_to_pk = {}
for x_id, x_name in zip(dis["x_id"].astype(str), dis["x_name"]):
    for part in x_id.split("_"):
        mondo_num_to_pk.setdefault(part, (x_id, x_name))
print("PrimeKG disease nodes:", len(dis))

def pk_for(mid):
    return mondo_num_to_pk.get(str(int(mid.split(":")[1])))

# 3. Match each DDXPlus disease
names_list = list(name_to_mondo.keys())
rows = []
for key, c in conds.items():
    name = c.get("cond-name-eng") or c.get("condition_name") or key
    icd_raw = str(c.get("icd10-id", ""))
    codes = [x.strip().upper() for x in re.split(r"[,;/ ]+", icd_raw) if x.strip()]
    hit, method = None, ""
    for code in codes:
        for cand in [code, code.split(".")[0]]:
            for mid in sorted(icd_to_mondo.get(cand, [])):
                pk = pk_for(mid)
                if pk:
                    hit, method = (mid, pk), "ICD-10 via MONDO" + ("" if cand == code else " (parent code)")
                    break
            if hit: break
        if hit: break
    score = ""
    if not hit:
        best = difflib.get_close_matches(name.lower(), names_list, n=1, cutoff=0.0)
        if best:
            mid = name_to_mondo[best[0]]
            pk = pk_for(mid)
            score = round(difflib.SequenceMatcher(None, name.lower(), best[0]).ratio(), 2)
            if pk:
                hit, method = (mid, pk), f"name match to '{best[0]}'"
    rows.append({
        "ddxplus_disease": name,
        "icd10": icd_raw,
        "mondo_id": hit[0] if hit else "",
        "mondo_name": mondo[hit[0]]["name"] if hit else "",
        "primekg_id": hit[1][0] if hit else "",
        "primekg_name": hit[1][1] if hit else "",
        "method": method or "no match",
        "name_score": score,
        "check": "OK?" if method.startswith("ICD") else "REVIEW",
    })

out = pd.DataFrame(rows).sort_values(["check", "ddxplus_disease"])
out.to_csv("mappings/ddxplus_disease_to_primekg.csv", index=False)
print(out["method"].str.split(" ").str[0].value_counts().to_string())
print("Saved mappings/ddxplus_disease_to_primekg.csv")
