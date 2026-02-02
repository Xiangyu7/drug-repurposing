import time
import os
import json
import re
from typing import Any, Dict, List, Tuple, Optional
import requests
import pandas as pd
from rapidfuzz import fuzz
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows

BASE = "https://clinicaltrials.gov/api/v2"
TIMEOUT = 30
SLEEP = 1.1

CACHE_DIR = "ctgov_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

AI_LABELS_IN = "ai_labels.csv"                 # 你现有的
OUT_CT_STRUCT = "ai_labels_ctgov_structured.csv"
OUT_LOW_XLSX = "manual_review_only_low_route2.xlsx"

# ----------------- helpers -----------------
def http_get(url: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
    max_retries = 3
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params or {}, timeout=TIMEOUT)
            if r.status_code == 429:
                retry = int(r.headers.get("Retry-After", "10"))
                time.sleep(retry + 1)
                continue
            r.raise_for_status()
            return r.json()
        except requests.exceptions.SSLError as e:
            if attempt < max_retries - 1:
                print(f"SSL error on attempt {attempt + 1}, retrying in 5 seconds...")
                time.sleep(5)
            else:
                raise e
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                print(f"Request error on attempt {attempt + 1}, retrying in 5 seconds...")
                time.sleep(5)
            else:
                raise e

def get_study(nct_id: str) -> dict:
    """Fetch CT.gov study JSON with on-disk cache to reduce 429s."""
    cache_path = os.path.join(CACHE_DIR, f"{nct_id}.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    data = http_get(f"{BASE}/studies/{nct_id}", params={"format": "json"})
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return data

def safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur

def find_keys_recursive(obj: Any, key_pred) -> List[Any]:
    """Return values whose key matches predicate in nested dict/list."""
    out = []
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if key_pred(k):
                    out.append(v)
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)
    return out

def extract_pvalues_from_analysis(analysis: Dict[str, Any]) -> List[float]:
    """
    Robustly extract numeric p-values from an analysis object by scanning keys containing 'pvalue'
    """
    vals = []

    # common: analysis might have pValue, pValueNum, pValueDescription etc.
    candidates = find_keys_recursive(
        analysis,
        lambda k: "pvalue" in k.lower() and "comment" not in k.lower() and "description" not in k.lower()
    )

    for c in candidates:
        if isinstance(c, (int, float)):
            vals.append(float(c))
        elif isinstance(c, str):
            m = re.search(r"0?\.\d+", c)
            if m:
                try:
                    vals.append(float(m.group(0)))
                except:
                    pass
        elif isinstance(c, dict):
            # sometimes { "value": 0.12 } or similar
            for v in c.values():
                if isinstance(v, (int, float)):
                    vals.append(float(v))
                elif isinstance(v, str):
                    m = re.search(r"0?\.\d+", v)
                    if m:
                        try:
                            vals.append(float(m.group(0)))
                        except:
                            pass

    # dedup & sanity
    vals = [v for v in vals if 0.0 <= v <= 1.0]
    return sorted(list(set(vals)))

def summarize_primary_outcome(om: Dict[str, Any]) -> Dict[str, Any]:
    title = om.get("title") or ""
    om_type = om.get("type") or ""
    timeframe = om.get("timeFrame") or om.get("timeframe") or ""
    desc = om.get("description") or ""

    analyses = om.get("analyses") or []
    all_p = []
    for a in analyses if isinstance(analyses, list) else []:
        if isinstance(a, dict):
            all_p.extend(extract_pvalues_from_analysis(a))

    # keep a compact p-value string
    p_str = ""
    if all_p:
        # keep up to 3 smallest p-values to be conservative about "any significant"
        p_str = ", ".join([f"p={p:.4g}" for p in sorted(all_p)[:3]])

    return {
        "primary_outcome_title": title,
        "primary_outcome_timeframe": timeframe,
        "primary_outcome_desc": desc,
        "primary_outcome_pvalues": p_str,
        "primary_outcome_has_analysis": 1 if len(analyses) > 0 else 0,
    }

def pick_best_primary_outcome(outcome_measures: List[Dict[str, Any]], endpoint_hint: str) -> Optional[Dict[str, Any]]:
    """
    RAG-style retrieval:
    - Prefer type == PRIMARY
    - Within PRIMARY, pick the one whose title best matches endpoint_hint (fuzzy)
    """
    if not outcome_measures:
        return None

    endpoint_hint = (endpoint_hint or "").strip()
    prim = [om for om in outcome_measures if str(om.get("type","")).upper() == "PRIMARY"]
    cand = prim if prim else outcome_measures

    if not endpoint_hint:
        return cand[0]

    best = None
    best_score = -1
    for om in cand:
        title = str(om.get("title",""))
        score = fuzz.partial_ratio(endpoint_hint.lower(), title.lower())
        if score > best_score:
            best_score = score
            best = om

    return best

def conservative_decide(pvalue_str: str, has_analysis: int) -> Tuple[str, str, str]:
    """
    Conservative decision:
    - If we have explicit p-value(s) from primary outcome analyses:
        p < 0.05 -> Y (but still MED because we may not know direction)
        p >= 0.05 -> N
    - If no analysis / no p-values -> U
    """
    pvals = []
    for m in re.finditer(r"p=(0?\.\d+)", pvalue_str or ""):
        try:
            pvals.append(float(m.group(1)))
        except:
            pass

    if pvals:
        minp = min(pvals)
        if minp < 0.05:
            return "Y", "POSITIVE", "MED"
        else:
            return "N", "NEGATIVE", "MED"

    # no p-values
    if has_analysis:
        # has analyses but no pValue field: keep unclear (needs PubMed or manual)
        return "U", "UNCLEAR", "LOW"
    return "U", "UNCLEAR", "LOW"

# ----------------- main -----------------
def main():
    df = pd.read_csv(AI_LABELS_IN)
    rows = []

    for _, r in df.iterrows():
        nct = str(r["nctId"]).strip()
        endpoint_hint = str(r.get("endpoint_name","") or "").strip()

        study = get_study(nct)
        time.sleep(SLEEP)

        rs = study.get("resultsSection", {}) or {}
        omm = rs.get("outcomeMeasuresModule", {}) or {}
        outcome_measures = omm.get("outcomeMeasures") or []
        if not isinstance(outcome_measures, list):
            outcome_measures = []

        best = pick_best_primary_outcome(outcome_measures, endpoint_hint)

        add = {
            "nctId": nct,
            "ctgov_url": f"https://clinicaltrials.gov/study/{nct}",
            "endpoint_name_hint": endpoint_hint,
        }

        if best:
            summ = summarize_primary_outcome(best)
            pem, out_label, conf = conservative_decide(
                summ["primary_outcome_pvalues"],
                summ["primary_outcome_has_analysis"]
            )
            add.update(summ)
            add.update({
                "primary_endpoint_met_ctgov": pem,
                "outcome_label_ctgov": out_label,
                "ai_confidence_ctgov": conf,
                "notes_ctgov": f"Structured CT.gov extraction from resultsSection.outcomeMeasuresModule.outcomeMeasures (PRIMARY). {summ['primary_outcome_pvalues']}".strip()
            })
        else:
            add.update({
                "primary_outcome_title": "",
                "primary_outcome_timeframe": "",
                "primary_outcome_desc": "",
                "primary_outcome_pvalues": "",
                "primary_outcome_has_analysis": 0,
                "primary_endpoint_met_ctgov": "U",
                "outcome_label_ctgov": "UNCLEAR",
                "ai_confidence_ctgov": "LOW",
                "notes_ctgov": "No outcomeMeasures found in resultsSection.outcomeMeasuresModule."
            })

        rows.append(add)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CT_STRUCT, index=False, encoding="utf-8-sig")

    # 只导出仍然低置信度的给你人工/下一步PubMed补全
    low = out[out["ai_confidence_ctgov"].isin(["LOW"])].copy()

    wb = Workbook()
    ws = wb.active
    ws.title = "review_low_only"
    for rr in dataframe_to_rows(low, index=False, header=True):
        ws.append(rr)
    ws.freeze_panes = "A2"
    wb.save(OUT_LOW_XLSX)

    print("DONE:")
    print(" -", OUT_CT_STRUCT)
    print(" -", OUT_LOW_XLSX, f"(rows: {len(low)})")

if __name__ == "__main__":
    main()
