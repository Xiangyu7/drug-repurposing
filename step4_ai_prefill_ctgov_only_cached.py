import time
import os
import json
import re
import pandas as pd
import requests
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows

BASE = "https://clinicaltrials.gov/api/v2"
TIMEOUT = 30
SLEEP = 1.2

CACHE_DIR = "ctgov_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

MANUAL_QUEUE_CSV = "manual_review_queue.csv"   # Step3 输出
OUT_AI = "ai_labels.csv"
OUT_LOW_XLSX = "manual_review_only_low.xlsx"

NEG_PATTERNS = [
    r"did not meet (the )?primary endpoint",
    r"failed to meet (the )?primary endpoint",
    r"no significant (difference|benefit)",
    r"not statistically significant",
    r"lack of efficacy",
    r"futility",
]
POS_PATTERNS = [
    r"met (the )?primary endpoint",
    r"statistically significant",
    r"superior to placebo",
]
PV_PAT = re.compile(r"\bp\s*[=<>]\s*0?\.\d+\b", re.IGNORECASE)
CI_PAT = re.compile(r"\b95%\s*ci\b|\bconfidence interval\b", re.IGNORECASE)
HR_PAT = re.compile(r"\bhr\s*\d", re.IGNORECASE)

def http_get(url, params=None):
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

def flatten_strings(obj):
    texts = []
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, str):
            t = cur.strip()
            if t:
                texts.append(t)
    return texts

def get_trial_text(study_json):
    ps = study_json.get("protocolSection", {}) or {}
    rs = study_json.get("resultsSection", {}) or {}
    outcomes = ps.get("outcomesModule", {}) or {}

    chunks = []
    # outcomes 定义
    if outcomes:
        chunks.append("\n".join(flatten_strings(outcomes)))
    # results
    if rs:
        chunks.append("\n".join(flatten_strings(rs)))
    text = "\n".join(chunks)
    return text, bool(rs)

def extract_primary_outcome_name(study_json):
    ps = study_json.get("protocolSection", {}) or {}
    outcomes = ps.get("outcomesModule", {}) or {}
    prim = outcomes.get("primaryOutcomes") or outcomes.get("primaryOutcomeMeasures") or []
    # v2 有时字段名不同，这里做宽容
    if isinstance(prim, list) and prim:
        item = prim[0] or {}
        name = item.get("measure") or item.get("name") or item.get("title") or ""
        return str(name).strip()
    return ""

def decide_label(text):
    t = text.lower()
    neg = any(re.search(p, t) for p in NEG_PATTERNS)
    pos = any(re.search(p, t) for p in POS_PATTERNS)
    has_stats = bool(PV_PAT.search(t) or CI_PAT.search(t) or HR_PAT.search(t))

    # primary endpoint met
    if neg:
        pem = "N"
        out = "NEGATIVE"
        conf = "MED" if has_stats else "MED"
    elif pos and has_stats:
        pem = "Y"
        out = "POSITIVE"
        conf = "MED"
    else:
        pem = "U"
        out = "UNCLEAR"
        conf = "LOW"

    # 如果同时出现正负信号
    if neg and pos:
        pem = "U"
        out = "MIXED"
        conf = "LOW"

    # failure reason（粗略）
    if out in ("NEGATIVE","NEUTRAL") or pem == "N":
        fr = "EFFICACY"
    else:
        fr = "UNCLEAR"

    # p值/CI 简单抓一段
    pv = PV_PAT.search(text)
    ptxt = pv.group(0) if pv else ""

    return pem, out, fr, ptxt, conf

def main():
    q = pd.read_csv(MANUAL_QUEUE_CSV)
    rows = []
    for _, r in q.iterrows():
        nct = str(r["nctId"]).strip()
        study = get_study(nct)
        time.sleep(SLEEP)

        text, has_results = get_trial_text(study)
        endpoint = extract_primary_outcome_name(study)

        pem, out, fr, ptxt, conf = decide_label(text)

        # notes（尽量给可审的理由）
        if not has_results:
            conf = "LOW"
            pem = "U"
            out = "UNCLEAR"
            fr = "UNCLEAR"
            notes = "No resultsSection in CT.gov JSON; cannot determine primary endpoint result from CT.gov alone."
        else:
            notes = f"Auto-extracted from CT.gov results/outcomes text. endpoint='{endpoint}'. signals: pem={pem}, label={out}. {ptxt}".strip()

        rows.append({
            "nctId": nct,
            "ctgov_url": "https://clinicaltrials.gov/study/" + nct,
            "primary_endpoint_met": pem,
            "outcome_label_human": out,          # 这里先用AI预填，后面人工可改
            "failure_reason_human": fr,
            "endpoint_name": endpoint,
            "p_value_or_CI": ptxt,
            "notes": notes,
            "ai_confidence": conf,
            "has_resultsSection": 1 if has_results else 0,
        })

    ai = pd.DataFrame(rows)
    ai.to_csv(OUT_AI, index=False, encoding="utf-8-sig")

    # 只导出 low 需要人工看的
    low = ai[(ai["ai_confidence"] == "LOW") | (ai["outcome_label_human"].isin(["MIXED","UNCLEAR"]))].copy()

    wb = Workbook()
    ws = wb.active
    ws.title = "review_low_only"
    for rr in dataframe_to_rows(low, index=False, header=True):
        ws.append(rr)
    ws.freeze_panes = "A2"
    wb.save(OUT_LOW_XLSX)

    print("DONE:")
    print(" -", OUT_AI)
    print(" -", OUT_LOW_XLSX, f"(rows to review: {len(low)})")

if __name__ == "__main__":
    main()
