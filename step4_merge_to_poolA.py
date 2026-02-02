import pandas as pd

TRIALS_CSV = "poolA_trials.csv"
DRUGLEVEL_CSV = "poolA_drug_level.csv"
FINAL_LABELS_CSV = "step4_final_trial_labels.csv"   # 你下载到当前目录

OUT_TRIALS_L = "poolA_trials_labeled.csv"
OUT_DRUG_L = "poolA_drug_level_labeled.csv"
OUT_NEG_DRUG_L = "poolA_negative_drug_level.csv"
OUT_QC = "qc_step4_merge_summary.csv"
OUT_MANUAL = "manual_review_minimal.csv"

def main():
    trials = pd.read_csv(TRIALS_CSV)
    drug = pd.read_csv(DRUGLEVEL_CSV)
    labels = pd.read_csv(FINAL_LABELS_CSV)

    # 统一 nctId
    for df in (trials, drug, labels):
        df["nctId"] = df["nctId"].astype(str).str.strip()

    # trial级合并标签
    keep = [
        "nctId",
        "primary_endpoint_met_final",
        "outcome_label_final",
        "confidence_final",
        "evidence_source",
        "primary_outcome_title",
        "primary_outcome_timeframe",
        "primary_outcome_pvalues",
        "notes_ctgov",
        "pubmed_pmids",
        "notes_pubmed",
    ]
    keep = [c for c in keep if c in labels.columns]
    trials_l = trials.merge(labels[keep], on="nctId", how="left")

    # 下沉到 drug-level
    drug_l = drug.merge(labels[keep], on="nctId", how="left")

    # 定义负结果池（保守版，适合平台）
    # 进入负结果池条件：
    # - primary_endpoint_met_final == "N"
    neg = drug_l[drug_l["primary_endpoint_met_final"].fillna("").astype(str).str.upper() == "N"].copy()

    # 导出
    trials_l.to_csv(OUT_TRIALS_L, index=False, encoding="utf-8-sig")
    drug_l.to_csv(OUT_DRUG_L, index=False, encoding="utf-8-sig")
    neg.to_csv(OUT_NEG_DRUG_L, index=False, encoding="utf-8-sig")

    # 导出最小人工队列（final=U）
    manual = drug_l[drug_l["primary_endpoint_met_final"].fillna("").astype(str).str.upper() == "U"][
        ["nctId","briefTitle","endpoint_name","primary_outcome_title","primary_outcome_pvalues","ctgov_url"]
        if "briefTitle" in drug_l.columns and "endpoint_name" in drug_l.columns and "ctgov_url" in drug_l.columns
        else ["nctId","primary_outcome_title","primary_outcome_pvalues"]
    ].drop_duplicates()
    manual.to_csv(OUT_MANUAL, index=False, encoding="utf-8-sig")

    # QC
    qc = []
    qc.append({"metric":"trials_total", "value":len(trials_l)})
    qc.append({"metric":"druglevel_total", "value":len(drug_l)})
    qc.append({"metric":"final_Y", "value":(drug_l["primary_endpoint_met_final"].fillna("").str.upper()=="Y").sum()})
    qc.append({"metric":"final_N", "value":(drug_l["primary_endpoint_met_final"].fillna("").str.upper()=="N").sum()})
    qc.append({"metric":"final_U", "value":(drug_l["primary_endpoint_met_final"].fillna("").str.upper()=="U").sum()})
    qc.append({"metric":"negative_druglevel_rows", "value":len(neg)})

    pd.DataFrame(qc).to_csv(OUT_QC, index=False, encoding="utf-8-sig")
    print("DONE:")
    print(" -", OUT_TRIALS_L)
    print(" -", OUT_DRUG_L)
    print(" -", OUT_NEG_DRUG_L)
    print(" -", OUT_MANUAL)
    print(" -", OUT_QC)

if __name__ == "__main__":
    main()
