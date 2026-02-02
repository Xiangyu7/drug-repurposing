#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, json, argparse
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd

# ----------------------
# Canonicalization (match step5/6)
# ----------------------
STOP_WORDS = {
    "tablet","tablets","capsule","capsules","injection","injectable","infusion","oral",
    "iv","intravenous","sc","subcutaneous","im","intramuscular","po",
    "qd","bid","tid","qod","qhs",
    "sustained","extended","release","er","sr","xr",
    "solution","suspension","gel","cream","patch","spray","drops","drop",
    "mg","g","mcg","ug","iu","ml",
}

def normalize_basic(x: str) -> str:
    s = str(x).lower().strip()
    s = re.sub(r"[\(\)\[\]\{\},;:/\\]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def canonicalize_name(x: str) -> str:
    s = normalize_basic(x)
    if not s:
        return ""
    s = re.sub(r"\b\d+(\.\d+)?\s*(mg|g|mcg|ug|iu|ml)\b", " ", s, flags=re.I)
    s = re.sub(r"\b\d+(\.\d+)?\b", " ", s)
    toks = [t for t in re.split(r"\s+", s) if t]
    toks = [t for t in toks if t not in STOP_WORDS]
    joined = " ".join(toks).replace("α","alpha").replace("β","beta")
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined

def safe_filename(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\-_]+", "_", str(s).strip().lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:80] or "drug"

def safe_join_unique(vals: List[str], sep="; ", max_chars=1200) -> str:
    vv = [str(v) for v in vals if v is not None and str(v).strip()]
    vv = sorted(set(vv))
    out = sep.join(vv)
    return out[:max_chars]

# ----------------------
# Endpoint / phase helpers
# ----------------------
PHASE_SCORE = {"PHASE4":4.0,"PHASE3":3.0,"PHASE2_PHASE3":2.5,"PHASE2":2.0,"PHASE1_PHASE2":1.5,"PHASE1":1.0}

def best_phase_score(phases: str) -> float:
    if pd.isna(phases): return 0.0
    parts = re.split(r"[;, ]+", str(phases))
    scores = [PHASE_SCORE.get(p.strip().upper(), 0.0) for p in parts if p.strip()]
    return max(scores) if scores else 0.0

def classify_endpoint(primary_outcome_title: str, conditions: str) -> str:
    t = (primary_outcome_title or "").lower()
    c = (conditions or "").lower()
    if any(k in t for k in ["plaque","cta","ct angiography","non-calcified","calcified","wall volume","mri","atheroma"]):
        return "PLAQUE_IMAGING"
    if any(k in t for k in ["mace","major adverse","first occurrence","event","death","mi","stroke"]):
        return "CV_EVENTS"
    if any(k in t for k in ["six-minute","6-minute","walk","treadmill","walking distance","maximum walking"]):
        return "PAD_FUNCTION"
    if any(k in c for k in ["peripheral artery disease","peripheral arterial disease","pad"]):
        return "PAD_TRACK"
    if any(k in t for k in ["ldl","apo","cholesterol","hscrp","il-6"]):
        return "BIOMARKER"
    return "OTHER"

# ----------------------
# Confidence cleaning (fix HIGH|MED|LOW etc.)
# ----------------------
def clean_conf(x: Any) -> Tuple[str, bool]:
    raw = str(x).upper().strip() if x is not None else ""
    ok = raw in {"HIGH","MED","LOW"}
    return (raw if ok else "LOW"), (not ok)

# ----------------------
# Safety rule-based blacklist (platform must-have)
# ----------------------
SAFETY_BLACKLIST_PATTERNS = [
    r"\bdexamethasone\b",
    r"\bprednisone\b",
    r"\bprednisolone\b",
    r"\bglucocorticoid\b",
    r"\bsteroid\b",
    r"\bimmunosuppress",
    r"\bbleed",
    r"\bhemorrh",
    r"\barrhythm",
]

def safety_rule_hit(drug_name: str, mechanisms: List[str], risks: List[str]) -> bool:
    text = " ".join([drug_name or ""] + (mechanisms or []) + (risks or []))
    low = text.lower()
    for pat in SAFETY_BLACKLIST_PATTERNS:
        if re.search(pat, low):
            return True
    return False

# ----------------------
# Evidence strength (avoid pubmed_total inflation)
# Use:
#  - supporting_evidence count (with PMID)
#  - RAG quality = avg top sentence score
#  - rag sentence count (small weight)
#  - pubmed_total small weight only
# ----------------------
def evidence_strength_score(pubmed_total: int, rag_sent_cnt: int, rag_avg_score: float, se_cnt: int, conf: str) -> float:
    # se_cnt: strongest signal (direct, cited)
    se_component = min(18.0, se_cnt * 3.0)  # up to 6 items -> 18

    # rag_avg_score usually small (~0.05-0.25); scale gently
    ragq_component = min(8.0, rag_avg_score * 60.0)  # avg 0.10 -> 6.0

    # rag sentence count is weak signal; cap
    ragcnt_component = min(4.0, rag_sent_cnt * 0.6)  # 5 -> 3.0

    # pubmed_total is noisy; only tiny weight, capped
    pub_component = min(3.0, min(pubmed_total, 120) * 0.02)  # 120 -> 2.4

    conf_bonus = {"HIGH":3.0, "MED":1.5, "LOW":0.0}.get(conf, 0.0)

    return max(0.0, min(30.0, se_component + ragq_component + ragcnt_component + pub_component + conf_bonus))

# ----------------------
# Load dossier helper
# ----------------------
def load_dossier(path: str) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def resolve_path(rank_path: str, p: str) -> str:
    p = str(p or "").strip()
    if not p:
        return ""
    if os.path.isabs(p):
        return p
    return os.path.join(os.path.dirname(os.path.abspath(rank_path)), p)

# ----------------------
# Main
# ----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", default="step6_rank.csv")
    ap.add_argument("--neg", default="poolA_negative_drug_level.csv")
    ap.add_argument("--outdir", default="step7_out")
    ap.add_argument("--target_disease", default="atherosclerosis")
    ap.add_argument("--topn", type=int, default=50)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    rank_path = os.path.abspath(args.rank)
    neg_path  = os.path.abspath(args.neg)

    rank = pd.read_csv(rank_path)
    neg  = pd.read_csv(neg_path)

    # required rank cols
    needed = {"drug_id","canonical_name","pubmed_total_articles","rag_top_sentences","llm_confidence","dossier_json","dossier_md"}
    missing = [c for c in needed if c not in rank.columns]
    if missing:
        raise ValueError(f"{args.rank} missing columns: {missing}")

    # canonicalize neg for join
    if "drug_raw" in neg.columns:
        neg["_canon"] = neg["drug_raw"].astype(str).apply(canonicalize_name)
    elif "drug_normalized" in neg.columns:
        neg["_canon"] = neg["drug_normalized"].astype(str).apply(canonicalize_name)
    else:
        raise ValueError("neg file needs drug_raw or drug_normalized")

    if args.debug:
        print("[DEBUG] rank_path:", rank_path)
        print("[DEBUG] columns:", list(rank.columns))
        print(rank[["canonical_name","pubmed_total_articles","rag_top_sentences","llm_confidence","dossier_json"]].head(5))

    # sort & topn
    if "rank_score" in rank.columns:
        rank = rank.sort_values("rank_score", ascending=False).head(args.topn).copy()
    else:
        rank = rank.head(args.topn).copy()

    cards_md = []
    cards_json = []
    manual_rows = []
    gating_rows = []
    structure_rows = []
    plan_rows = []

    for _, rr in rank.iterrows():
        drug_id = str(rr["drug_id"]).strip()
        canon   = str(rr["canonical_name"]).strip()
        pubmed_total = int(rr.get("pubmed_total_articles", 0) or 0)
        rag_sent_cnt = int(rr.get("rag_top_sentences", 0) or 0)

        conf, conf_dirty = clean_conf(rr.get("llm_confidence", "LOW"))

        dossier_json_path = resolve_path(rank_path, rr.get("dossier_json",""))
        dossier_md_path   = resolve_path(rank_path, rr.get("dossier_md",""))

        dossier = load_dossier(dossier_json_path)
        llm = {}
        mechanisms = []
        risks = []
        supporting_evidence = []
        rag_avg_score = 0.0

        if dossier:
            llm = dossier.get("llm_structured", {}) if isinstance(dossier.get("llm_structured"), dict) else {}
            mechanisms = llm.get("proposed_mechanisms", []) or []
            risks = llm.get("key_risks", []) or []
            supporting_evidence = llm.get("supporting_evidence", []) or []

            # rag avg score from dossier if available
            top_sents = (dossier.get("pubmed_rag", {}) or {}).get("top_sentences", []) or []
            scores = []
            for s in top_sents[:8]:
                try:
                    scores.append(float(s.get("score", 0.0)))
                except Exception:
                    pass
            rag_avg_score = (sum(scores) / len(scores)) if scores else 0.0

        # supporting evidence count with PMID
        se_cnt = 0
        for ev in supporting_evidence:
            pmid = str(ev.get("pmid","")).strip()
            if pmid:
                se_cnt += 1

        # CT.gov negative evidence block
        tr = neg[neg["_canon"].str.lower() == canon.lower()].copy()
        trial_lines = []
        endpoint_type = "OTHER"
        if len(tr):
            first = tr.iloc[0]
            endpoint_type = classify_endpoint(str(first.get("primary_outcome_title","")), str(first.get("conditions","")))
        for _, t in tr.iterrows():
            trial_lines.append(
                f"- {t.get('nctId','')} | {t.get('conditions','')} | {t.get('phase','')} | primary: {t.get('primary_outcome_title','')} | {t.get('primary_outcome_pvalues','')}"
            )
        trial_block = "\n".join(trial_lines) if trial_lines else "- (no negative trial row found)"

        # Safety rule hit (hard guardrail)
        safety_hit = safety_rule_hit(canon, mechanisms, risks)

        # Phase score
        phase_score = best_phase_score(str(rr.get("phases", rr.get("phase",""))))

        # Evidence strength (new)
        evidence_strength = evidence_strength_score(pubmed_total, rag_sent_cnt, rag_avg_score, se_cnt, conf)

        # Mechanism plausibility (simple but robust)
        mech_plaus = min(20.0, 8.0 + se_cnt * 2.0 + (2.0 if mechanisms else 0.0))

        # Translatability
        trans = min(20.0, 8.0 + phase_score * 3.0 + (4.0 if endpoint_type in {"PLAQUE_IMAGING","CV_EVENTS"} else 1.0))

        # Safety fit
        safety_fit = 12.0
        if safety_hit:
            safety_fit -= 6.0
        safety_fit = max(0.0, min(20.0, safety_fit))

        # Practicality
        practic = min(10.0, 2.0 + phase_score * 2.0)

        total = round(evidence_strength + mech_plaus + trans + safety_fit + practic, 1)

        # Gate (with safety cap)
        if total >= 70 and safety_fit >= 10 and evidence_strength >= 14:
            gate = "GO"
        elif total >= 50 and safety_fit >= 6:
            gate = "MAYBE"
        else:
            gate = "NO-GO"

        # Hard cap: if safety blacklist hit, do not allow GO (platform conservative)
        if safety_hit and gate == "GO":
            gate = "MAYBE"

        # Manual review conditions (minimize)
        why = []
        if not dossier:
            why.append("missing_dossier")
        if conf_dirty:
            why.append("dirty_llm_confidence")
        if conf == "LOW":
            why.append("llm_conf_LOW")
        if se_cnt < 2:
            why.append("weak_supporting_evidence")
        if rag_sent_cnt < 4:
            why.append("thin_rag")
        if pubmed_total < 6:
            why.append("thin_pubmed")
        if safety_hit:
            why.append("safety_blacklist_hit")

        if why:
            manual_rows.append({
                "drug_id": drug_id,
                "canonical_name": canon,
                "why": ";".join(why),
                "action": "Human quick check: (1) confirm MoA consistency; (2) choose 2-3 readouts; (3) confirm safety-fit red flags.",
                "dossier_md": dossier_md_path
            })

        # Hypothesis (lightweight; relies on mechanism or fallback)
        top_mech = mechanisms[0] if mechanisms else "a vascular/inflammatory pathway (needs human confirm)"
        h1 = f"{canon} may modulate {top_mech} → affect {args.target_disease}-relevant phenotypes. Validate via endothelial/macrophage biomarkers and plaque/function endpoints."

        cards_md.append(f"""## {canon} ({drug_id})
**Gate:** {gate} | **Total:** {total}  
Evidence={evidence_strength:.1f}/30 | Mech={mech_plaus:.1f}/20 | Trans={trans:.1f}/20 | Safety={safety_fit:.1f}/20 | Pract={practic:.1f}/10

**PubMed:** {pubmed_total} | **RAG sentences:** {rag_sent_cnt} | **RAG avg score:** {rag_avg_score:.3f} | **LLM conf:** {conf} {"(DIRTY)" if conf_dirty else ""}  
**Safety blacklist hit:** {"YES" if safety_hit else "NO"} | **Endpoint type:** {endpoint_type}

### CT.gov negative evidence
{trial_block}

### Mechanism (from dossier)
{safe_join_unique([str(x) for x in mechanisms[:6]], sep="; ", max_chars=800) if mechanisms else "(missing/weak; see manual queue)"}

### Hypothesis (H1)
{h1}

### Supporting evidence (count={se_cnt})
{("- " + "\\n- ".join([f"PMID:{e.get('pmid','')} | {str(e.get('claim',''))[:120]}" for e in (supporting_evidence or [])[:6]])) if supporting_evidence else "(none)"}
""")

        cards_json.append({
            "drug_id": drug_id,
            "canonical_name": canon,
            "pubmed_total_articles": pubmed_total,
            "rag_top_sentences": rag_sent_cnt,
            "rag_avg_score": rag_avg_score,
            "llm_confidence": conf,
            "llm_confidence_dirty": conf_dirty,
            "supporting_evidence_count": se_cnt,
            "endpoint_type": endpoint_type,
            "safety_blacklist_hit": safety_hit,
            "scores": {
                "evidence_strength_0_30": round(evidence_strength,1),
                "mechanism_plausibility_0_20": round(mech_plaus,1),
                "translatability_0_20": round(trans,1),
                "safety_fit_0_20": round(safety_fit,1),
                "practicality_0_10": round(practic,1),
                "total_score_0_100": total,
            },
            "gate": gate,
            "dossier_json": dossier_json_path,
            "dossier_md": dossier_md_path
        })

        gating_rows.append({
            "drug": canon,
            "drug_id": drug_id,
            "endpoint_type": endpoint_type,
            "pubmed_total_articles": pubmed_total,
            "rag_top_sentences": rag_sent_cnt,
            "rag_avg_score": round(rag_avg_score, 4),
            "llm_confidence": conf,
            "llm_confidence_dirty": "YES" if conf_dirty else "NO",
            "supporting_evidence_count": se_cnt,
            "safety_blacklist_hit": "YES" if safety_hit else "NO",
            "evidence_strength_0_30": round(evidence_strength,1),
            "mechanism_plausibility_0_20": round(mech_plaus,1),
            "translatability_0_20": round(trans,1),
            "safety_fit_0_20": round(safety_fit,1),
            "practicality_0_10": round(practic,1),
            "total_score_0_100": total,
            "preliminary_gate": gate,
            "dossier_md": dossier_md_path
        })

        # Validation plan (template)
        plan_rows.append({
            "drug": canon, "drug_id": drug_id, "stage": "7.4.1_data",
            "objective": "Extract 3 PMID-backed claims; confirm directionality and contradictions.",
            "must_human_review": "NO"
        })
        plan_rows.append({
            "drug": canon, "drug_id": drug_id, "stage": "7.4.2_in_vitro",
            "objective": "Pick 2–3 readouts (phenotype + mechanism + toxicity).",
            "must_human_review": "YES"
        })
        plan_rows.append({
            "drug": canon, "drug_id": drug_id, "stage": "7.4.3_in_vivo_gate",
            "objective": "Only if in-vitro shows clear phenotype shift + biomarkers; then ApoE-/- or LDLR-/- as appropriate.",
            "must_human_review": "YES"
        })

        structure_rows.append({
            "drug": canon, "drug_id": drug_id,
            "structure_needed": "NO",
            "when_yes": "YES only for novel off-target binding hypothesis or lead optimization; otherwise validate with biomarkers/cell assays first."
        })

    # write outputs
    out_md = os.path.join(args.outdir, "step7_hypothesis_cards.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(f"# Step7 Hypothesis Cards (target={args.target_disease})\n\n" + "\n".join(cards_md))

    pd.DataFrame(gating_rows).to_csv(os.path.join(args.outdir, "step7_gating_decision.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(plan_rows).to_csv(os.path.join(args.outdir, "step7_validation_plan.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(structure_rows).to_csv(os.path.join(args.outdir, "step7_structure_needed.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(manual_rows).drop_duplicates().to_csv(os.path.join(args.outdir, "step7_manual_review_queue.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(args.outdir, "step7_cards.json"), "w", encoding="utf-8") as f:
        json.dump(cards_json, f, ensure_ascii=False, indent=2)

    print("DONE Step7 platform:", args.outdir)
    print(" - step7_gating_decision.csv")
    print(" - step7_manual_review_queue.csv")
    print(" - step7_hypothesis_cards.md")

if __name__ == "__main__":
    main()
