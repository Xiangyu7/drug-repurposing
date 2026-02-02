import os
import time
import json
import re
from typing import Any, Dict, List, Tuple, Optional

import requests
import pandas as pd

BASE = "https://clinicaltrials.gov/api/v2"
SLEEP_SECONDS = 1.3
TIMEOUT = 30

IN_QUEUE = "manual_review_queue.csv"
OUT_AIDS = "auto_review_aids.csv"
CACHE_DIR = "./ctgov_cache"   # 缓存每个 NCT 的 JSON，避免重复拉取

NEG_HINTS = [
    r"did not meet (the )?primary endpoint",
    r"failed to meet (the )?primary endpoint",
    r"no significant (difference|benefit)",
    r"not statistically significant",
    r"lack of efficacy",
    r"futility",
    r"no efficacy",
    r"not superior to placebo",
]
POS_HINTS = [
    r"met (the )?primary endpoint",
    r"statistically significant improvement",
    r"superior to placebo",
]

def http_get(url: str) -> Dict[str, Any]:
    r = requests.get(url, timeout=TIMEOUT)
    if r.status_code == 429:
        retry = int(r.headers.get("Retry-After", "10"))
        time.sleep(retry + 1)
        r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()

def load_or_fetch(nct_id: str) -> Dict[str, Any]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    fp = os.path.join(CACHE_DIR, f"{nct_id}.json")
    if os.path.exists(fp):
        with open(fp, "r", encoding="utf-8") as f:
            return json.load(f)
    data = http_get(f"{BASE}/studies/{nct_id}?format=json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    time.sleep(SLEEP_SECONDS)
    return data

def safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur

def flatten_strings(obj: Any, limit: int = 6000) -> str:
    texts = []
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, str):
            texts.append(cur)
        if sum(len(t) for t in texts) > limit:
            break
    return "\n".join(texts)

def find_regex_snippets(text: str, patterns: List[str], max_snips: int = 3) -> List[str]:
    snips = []
    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if m:
            start = max(0, m.start() - 80)
            end = min(len(text), m.end() + 80)
            snips.append(text[start:end].replace("\n", " "))
            if len(snips) >= max_snips:
                break
    return snips

def extract_primary_outcomes(protocol_section: Dict[str, Any]) -> List[str]:
    """
    v2 的结构在不同研究可能略有差异，这里用“宽松抽取”：
    - 优先 outcomeMeasuresModule.primaryOutcomeMeasures（如果存在）
    - 否则 fallback：在 protocolSection 里找包含 primary + outcome 的字符串片段（弱）
    """
    out = []
    om = protocol_section.get("outcomesModule") or protocol_section.get("outcomeMeasuresModule") or {}
    pom = om.get("primaryOutcomeMeasures") or om.get("primaryOutcomes") or []
    if isinstance(pom, list) and pom:
        for x in pom[:5]:
            # 常见字段：measure / description / timeFrame
            measure = (x.get("measure") or x.get("name") or "").strip()
            tf = (x.get("timeFrame") or x.get("time_frame") or "").strip()
            desc = (x.get("description") or "").strip()
            s = " | ".join([k for k in [measure, tf, desc] if k])
            if s:
                out.append(s[:300])
    return out

def suggest_label(results_text: str) -> Tuple[str, str]:
    txt = results_text.lower()
    neg = any(re.search(p, txt) for p in NEG_HINTS)
    pos = any(re.search(p, txt) for p in POS_HINTS)
    if neg and not pos:
        return ("NEGATIVE", "LOW/MED (auto)")
    if pos and not neg:
        return ("POSITIVE", "LOW/MED (auto)")
    if neg and pos:
        return ("MIXED", "LOW (auto)")
    return ("UNCLEAR", "LOW (auto)")

def main():
    q = pd.read_csv(IN_QUEUE)
    rows = []

    for nct in q["nctId"].astype(str).tolist():
        try:
            study = load_or_fetch(nct)
        except Exception as e:
            rows.append({"nctId": nct, "error": str(e)})
            continue

        ps = study.get("protocolSection", {}) or {}
        rs = study.get("resultsSection", {}) or {}

        title = safe_get(ps, ["identificationModule", "briefTitle"], "")
        phases = safe_get(ps, ["designModule", "phases"], [])
        phase_str = ",".join(phases) if isinstance(phases, list) else (phases or "")
        has_results = 1 if bool(rs) else 0

        prim = extract_primary_outcomes(ps)
        prim_join = " || ".join(prim) if prim else ""

        # 从 resultsSection 抽取可读文本（用于关键词提示、p值/CI片段）
        rtxt = flatten_strings(rs, limit=12000)
        # 抽几个“p= / CI / met endpoint”附近的片段
        pv_snips = find_regex_snippets(rtxt, [r"\bp\s*=\s*0\.\d+", r"95%\s*CI", r"did not meet", r"met (the )?primary endpoint"])
        pv_join = " || ".join(pv_snips)

        sugg_label, sugg_conf = suggest_label(rtxt)
        rows.append({
            "nctId": nct,
            "briefTitle": title,
            "phases": phase_str,
            "has_resultsSection": has_results,
            "primary_outcomes_extracted": prim_join,
            "stats_or_conclusion_snippets": pv_join,
            "auto_suggest_outcome_label": sugg_label,
            "auto_suggest_confidence": sugg_conf,
            "ctgov_url": f"https://clinicaltrials.gov/study/{nct}",
        })

    pd.DataFrame(rows).to_csv(OUT_AIDS, index=False, encoding="utf-8-sig")
    print(f"DONE: wrote {OUT_AIDS} (and cached JSON into {CACHE_DIR}/)")

if __name__ == "__main__":
    main()
