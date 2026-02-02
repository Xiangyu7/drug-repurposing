import pandas as pd

CT_STRUCT = "ai_labels_ctgov_structured.csv"
PUBMED_SUPP = "ai_labels_pubmed_supplement.csv"

OUT_FINAL = "step4_final_trial_labels.csv"
OUT_MANUAL = "step4_manual_review_minimal.csv"

def norm(x):
    if pd.isna(x):
        return ""
    return str(x).strip().upper()

ct = pd.read_csv(CT_STRUCT)
pm = pd.read_csv(PUBMED_SUPP)

ct["nctId"] = ct["nctId"].astype(str).str.strip()
pm["nctId"] = pm["nctId"].astype(str).str.strip()
pm = pm.drop_duplicates(subset=["nctId"])

m = ct.merge(pm, on="nctId", how="left")

rows = []
for _, r in m.iterrows():
    nct = r["nctId"]
    ct_pem = norm(r.get("primary_endpoint_met_ctgov"))
    ct_lab = norm(r.get("outcome_label_ctgov"))
    ct_conf = norm(r.get("ai_confidence_ctgov"))

    pm_pem = norm(r.get("primary_endpoint_met_pubmed"))
    pm_lab = norm(r.get("outcome_label_pubmed"))
    pm_conf = norm(r.get("ai_confidence_pubmed"))

    if ct_pem in {"Y", "N"}:
        pem_f = ct_pem
        lab_f = ct_lab or ("POSITIVE" if ct_pem == "Y" else "NEGATIVE")
        conf_f = ct_conf or "MED"
        src = "CTGOV_STRUCTURED"
    elif pm_pem in {"Y", "N"}:
        pem_f = pm_pem
        lab_f = pm_lab or ("POSITIVE" if pm_pem == "Y" else "NEGATIVE")
        conf_f = pm_conf or "MED"
        src = "PUBMED"
    else:
        pem_f = "U"
        lab_f = "UNCLEAR"
        conf_f = "LOW"
        src = "UNRESOLVED"

    rows.append({
        "nctId": nct,
        "ctgov_url": r.get("ctgov_url", f"https://clinicaltrials.gov/study/{nct}"),
        "primary_endpoint_met_final": pem_f,
        "outcome_label_final": lab_f,
        "confidence_final": conf_f,
        "evidence_source": src,

        "primary_outcome_title": r.get("primary_outcome_title",""),
        "primary_outcome_timeframe": r.get("primary_outcome_timeframe",""),
        "primary_outcome_pvalues": r.get("primary_outcome_pvalues",""),
        "primary_outcome_has_analysis": r.get("primary_outcome_has_analysis",""),
        "notes_ctgov": r.get("notes_ctgov",""),

        "pubmed_pmids": r.get("pubmed_pmids",""),
        "notes_pubmed": r.get("notes_pubmed",""),

        "primary_endpoint_met_ctgov": ct_pem,
        "outcome_label_ctgov": ct_lab,
        "ai_confidence_ctgov": ct_conf,
        "primary_endpoint_met_pubmed": pm_pem,
        "outcome_label_pubmed": pm_lab,
        "ai_confidence_pubmed": pm_conf,
    })

final_df = pd.DataFrame(rows)
final_df.to_csv(OUT_FINAL, index=False, encoding="utf-8-sig")

manual = final_df[final_df["primary_endpoint_met_final"] == "U"][[
    "nctId","ctgov_url","primary_outcome_title","primary_outcome_pvalues",
    "notes_ctgov","pubmed_pmids","notes_pubmed"
]]
manual.to_csv(OUT_MANUAL, index=False, encoding="utf-8-sig")

print(final_df["primary_endpoint_met_final"].value_counts())
print("manual queue rows:", len(manual))
