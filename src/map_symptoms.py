# I match each DDXPlus symptom and history question to the closest HPO phenotype that exists in PrimeKG
import json, re
from collections import defaultdict
import pandas as pd

ev = json.load(open("data/raw/ddxplus/release_evidences.json", encoding="utf-8"))
first = next(iter(ev.values()))
print("Fields in each DDXPlus evidence:", list(first.keys()))

# 1. Read HPO names and exact synonyms
hpo, cur = {}, None
for line in open("data/raw/ontologies/hp.obo", encoding="utf-8"):
    line = line.rstrip("\n")
    if line == "[Term]":
        cur = {"id": None, "labels": [], "obsolete": False}
        continue
    if line.startswith("["):
        cur = None
        continue
    if cur is None:
        continue
    if line.startswith("id: HP:"):
        cur["id"] = line[4:]
        hpo[cur["id"]] = cur
    elif line.startswith("name: "):
        cur["labels"].insert(0, line[6:])
    elif line.startswith("synonym: ") and " EXACT" in line:
        mm = re.match(r'synonym: "(.*)" EXACT', line)
        if mm:
            cur["labels"].append(mm.group(1))
    elif line.startswith("is_obsolete: true"):
        cur["obsolete"] = True

# 2. Keep only HPO terms that are phenotype nodes in PrimeKG
kg = pd.read_csv("data/raw/primekg/kg.csv", usecols=["x_id", "x_type", "x_name"], low_memory=False)
phe = kg[kg["x_type"] == "effect/phenotype"].drop_duplicates("x_id")
pk_ids = dict(zip(phe["x_id"].astype(str), phe["x_name"]))
print("HPO terms:", len(hpo), "| PrimeKG phenotype nodes:", len(pk_ids))

STOP = set("""do you have are your the any a an of in on or and with ever been feel feeling that this is there did
does recently past last weeks week months month currently usually had has to at for from by as it its be
which what where how when who whom than then now also very more most some such other into about over under
experiencing experienced suffer suffered suffering noticed notice think believe known know diagnosed""".split())

def tokens(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP}

# 3. Build a word index over HPO labels that exist in PrimeKG
index = defaultdict(set)
labels = []
for hid, t in hpo.items():
    if t["obsolete"] or not t["id"]:
        continue
    num = str(int(hid.split(":")[1]))
    if num not in pk_ids:
        continue
    for lab in t["labels"]:
        toks = tokens(lab)
        if not toks:
            continue
        k = len(labels)
        labels.append((hid, num, lab, toks))
        for w in toks:
            index[w].add(k)

# 4. Match each DDXPlus evidence
rows = []
for code, e in ev.items():
    q = e.get("question_en") or e.get("question_fr") or e.get("name") or code
    qt = tokens(q)
    scores = []
    cands = set().union(*(index.get(w, set()) for w in qt)) if qt else set()
    for k in cands:
        hid, num, lab, lt = labels[k]
        overlap = len(qt & lt)
        score = overlap / len(qt | lt) + 0.15 * (overlap / len(lt))
        scores.append((round(score, 2), hid, num, lab))
    scores.sort(reverse=True)
    best = scores[0] if scores else None
    seen, top3 = set(), []
    for s in scores:
        if s[1] not in seen:
            seen.add(s[1])
            top3.append(f"{s[3]} ({s[0]})")
        if len(top3) == 3:
            break
    status = "NO MATCH"
    if best and best[0] >= 0.55:
        status = "AUTO"
    elif best and best[0] >= 0.25:
        status = "REVIEW"
    rows.append({
        "evidence_code": code,
        "type": "history" if e.get("is_antecedent") else "symptom",
        "question": q,
        "hpo_id": best[1] if best and status != "NO MATCH" else "",
        "primekg_id": best[2] if best and status != "NO MATCH" else "",
        "primekg_name": pk_ids.get(best[2], "") if best and status != "NO MATCH" else "",
        "score": best[0] if best else 0,
        "top3_candidates": " | ".join(top3),
        "check": status,
    })

out = pd.DataFrame(rows).sort_values(["check", "type", "evidence_code"])
out.to_csv("mappings/ddxplus_evidence_to_primekg.csv", index=False)
print("\nResult by type:")
print(pd.crosstab(out["type"], out["check"]).to_string())
print("\nSaved mappings/ddxplus_evidence_to_primekg.csv")