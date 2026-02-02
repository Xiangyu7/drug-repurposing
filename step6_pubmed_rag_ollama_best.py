#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
step6_pubmed_rag_ollama_best.py  (Platform-ready + QC)

Fixes:
  1) Evidence attribution QC: supporting_evidence evidence_snippet must contain drug/alias tokens
  2) Topic mismatch QC: top sentences must match CV/atherosclerosis topic keywords sufficiently
  3) alias_only query is CONDITIONAL (only when initial recall is low)
  4) manual_review_queue always written with headers (never BOM-only)
  5) Resume-safe; FORCE_REBUILD and REFRESH_EMPTY_CACHE supported

Recommended (16GB):
  ollama pull qwen2.5:7b-instruct
  export OLLAMA_MODEL="qwen2.5:7b-instruct"
"""

import os, re, json, time, hashlib
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd
import requests
from lxml import etree
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ======================
# Inputs
# ======================
NEG_SUMMARY_CSV = os.getenv("NEG_SUMMARY_CSV", "negative_drug_summary.csv")
NEG_TRIALS_CSV  = os.getenv("NEG_TRIALS_CSV",  "poolA_negative_drug_level.csv")

# Optional alias override CSV:
# canonical_name,aliases
# dexamethasone,"dexamethasone; DXM"
# apolipoprotein a-i human apoa-i,"apoA-I; apolipoprotein A-I; CSL112; CSL-112; D4F"
ALIAS_OVERRIDE_CSV = os.getenv("ALIAS_OVERRIDE_CSV", "step6_alias_overrides.csv")

# ======================
# Outputs
# ======================
OUT_JSON_DIR = os.getenv("OUT_JSON_DIR", "dossiers_json")
OUT_MD_DIR   = os.getenv("OUT_MD_DIR",   "dossiers_md")
CACHE_DIR    = os.getenv("CACHE_DIR",    "pubmed_cache_best")

RANK_CSV   = os.getenv("RANK_CSV",   "step6_rank.csv")
MANUAL_CSV = os.getenv("MANUAL_CSV", "step6_manual_review_queue.csv")
RUN_LOG    = os.getenv("RUN_LOG",    "step6_run_log.jsonl")

# ======================
# Switches
# ======================
FORCE_REBUILD = os.getenv("FORCE_REBUILD", "0") == "1"
REFRESH_EMPTY_CACHE = os.getenv("REFRESH_EMPTY_CACHE", "0") == "1"

# alias_only will be used only if initial pmid count < threshold (reduces topic pollution)
ALIAS_ONLY_TRIGGER_MIN_PMIDS = int(os.getenv("ALIAS_ONLY_TRIGGER_MIN_PMIDS", "20"))

# topic mismatch threshold: fraction of top sentences matching topic keywords
TOPIC_MATCH_MIN_RATIO = float(os.getenv("TOPIC_MATCH_MIN_RATIO", "0.25"))

# minimum supporting evidence count after QC; otherwise downgrade confidence and manual review
MIN_SUPPORT_EVIDENCE_AFTER_QC = int(os.getenv("MIN_SUPPORT_EVIDENCE_AFTER_QC", "2"))

# ======================
# Ollama
# ======================
OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct").strip()
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))

# ======================
# PubMed E-utilities
# ======================
ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

NCBI_TOOL  = os.getenv("NCBI_TOOL", "repurpose_rag_pipeline")
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "")
NCBI_DELAY_SEC = float(os.getenv("NCBI_DELAY_SEC", "0.45"))

PUBMED_MAX_PMIDS = int(os.getenv("PUBMED_MAX_PMIDS", "120"))
EFETCH_BATCH = int(os.getenv("EFETCH_BATCH", "200"))

# ======================
# Target disease & query terms
# ======================
TARGET_DISEASE = os.getenv("TARGET_DISEASE", "atherosclerosis")

DISEASE_TERMS = os.getenv(
    "DISEASE_TERMS",
    "atherosclerosis OR coronary OR plaque OR \"acute coronary\" OR \"coronary artery disease\" OR LDL OR ApoB OR inflammation"
)
MECH_TERMS = os.getenv(
    "MECH_TERMS",
    "mechanism OR pathway OR target OR macrophage OR endothelial OR foam cell OR oxLDL OR VCAM1 OR ICAM1 OR NLRP3 OR NF-kB"
)

# Topic keywords for QC-2 (broad CV-centric; tune via env if needed)
TOPIC_KEYWORDS = [x.strip().lower() for x in os.getenv(
    "TOPIC_KEYWORDS",
    "atherosclerosis,plaque,coronary,cardiovascular,oxldl,ldl,apob,foam cell,macrophage,endothelial,vcam,icam,cholesterol efflux,hdl,abca1,abcg1,artery,vascular"
).split(",") if x.strip()]

# ======================
# RAG params
# ======================
TOP_K_DOCS = int(os.getenv("TOP_K_DOCS", "10"))
TOP_K_SENTENCES = int(os.getenv("TOP_K_SENTENCES", "14"))
MAX_SNIPPETS_FOR_LLM = int(os.getenv("MAX_SNIPPETS_FOR_LLM", "10"))
MAX_SNIPPET_CHARS = int(os.getenv("MAX_SNIPPET_CHARS", "260"))
MAX_TRIAL_BLOCK_CHARS = int(os.getenv("MAX_TRIAL_BLOCK_CHARS", "1600"))

# ======================
# Canonicalization (match Step5)
# ======================
STOP_WORDS = {
    "tablet","tablets","capsule","capsules","injection","injectable","infusion","oral",
    "iv","intravenous","sc","subcutaneous","im","intramuscular","po",
    "qd","bid","tid","qod","qhs",
    "sustained","extended","release","er","sr","xr",
    "solution","suspension","gel","cream","patch","spray","drops","drop",
    "mg","g","mcg","ug","iu","ml",
}

JUNK_ALIASES = {
    "nr","na","n/a","none","unknown","placebo","control","standard care",
    "tablet","capsule","injection","infusion","drug","biological","genetic"
}

def normalize_basic(x: str) -> str:
    s = str(x).lower().strip() if x is not None else ""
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
    joined = " ".join(toks).replace("α", "alpha").replace("β", "beta")
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined

def safe_filename(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\-_]+", "_", str(s).strip().lower())
    return re.sub(r"_+", "_", s).strip("_")[:80] or "drug"

def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def ensure_dirs():
    os.makedirs(OUT_JSON_DIR, exist_ok=True)
    os.makedirs(OUT_MD_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

def append_log(obj: Dict[str, Any]):
    with open(RUN_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def is_bad_alias(a: str) -> bool:
    aa = str(a).strip().strip('"').strip("'").strip()
    if not aa:
        return True
    low = aa.lower()
    if low in JUNK_ALIASES:
        return True
    if len(aa) <= 2:
        return True
    if re.fullmatch(r"\d+", aa):
        return True
    if len(aa) <= 3 and low not in {"hgf","hdl","ldl","apo"}:
        return True
    return False


# ======================
# QC helpers
# ======================
def normalize_for_contains(s: str) -> str:
    x = (s or "").lower()
    x = re.sub(r"[^a-z0-9]+", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x

def build_alias_tokens(aliases: List[str]) -> List[str]:
    toks=set()
    for a in (aliases or []):
        aa=str(a).strip()
        if not aa:
            continue
        toks.add(aa.lower())
        toks.add(normalize_for_contains(aa))
        toks.add(re.sub(r"[\s\-]+", "", aa.lower()))
    out=[]
    for t in toks:
        tt=t.strip()
        if not tt or len(tt) <= 2:
            continue
        out.append(tt)
    return sorted(set(out), key=lambda x: (-len(x), x))

def snippet_mentions_alias(snippet: str, alias_tokens: List[str]) -> bool:
    s0=(snippet or "").lower()
    s1=normalize_for_contains(snippet or "")
    s2=re.sub(r"[\s\-]+", "", s0)
    for t in alias_tokens:
        if len(t) <= 2:
            continue
        if t in s0 or t in s1 or t in s2:
            return True
    return False

def topic_match_ratio(top_sentences: List[Dict[str,Any]]) -> float:
    if not top_sentences:
        return 0.0
    hits=0
    for s in top_sentences:
        txt=(s.get("sentence","") or "").lower()
        if any(k in txt for k in TOPIC_KEYWORDS):
            hits += 1
    return hits / max(1, len(top_sentences))


# ======================
# PubMed client
# ======================
@dataclass
class PubMedArticle:
    pmid: str
    title: str
    journal: str
    year: str
    abstract: str

def http_get(url: str, params: Dict[str, Any], timeout=60) -> requests.Response:
    retries = 4
    backoff_base = 1.5
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.exceptions.RequestException as e:
            last = e
            if attempt == retries - 1:
                raise
            time.sleep(backoff_base * (2 ** attempt))
    raise last  # type: ignore

def pubmed_esearch(query: str, retmax: int) -> List[str]:
    params = {"db":"pubmed","term":query,"retmode":"json","retmax":retmax,"tool":NCBI_TOOL}
    if NCBI_EMAIL:
        params["email"] = NCBI_EMAIL
    r = http_get(ESEARCH, params=params)
    time.sleep(NCBI_DELAY_SEC)
    data = r.json()
    return data.get("esearchresult", {}).get("idlist", []) or []

def pubmed_efetch(pmids: List[str]) -> List[PubMedArticle]:
    if not pmids:
        return []
    params = {"db":"pubmed","id":",".join(pmids),"retmode":"xml","tool":NCBI_TOOL}
    if NCBI_EMAIL:
        params["email"] = NCBI_EMAIL
    r = http_get(EFETCH, params=params)
    time.sleep(NCBI_DELAY_SEC)

    xml = r.text.encode("utf-8", errors="ignore")
    try:
        root = etree.fromstring(xml)
    except Exception:
        return []

    arts: List[PubMedArticle] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = (art.findtext(".//PMID") or "").strip()
        title = (art.findtext(".//ArticleTitle") or "").strip()
        journal = (art.findtext(".//Journal/Title") or "").strip()
        year = (art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or "").strip()
        abs_nodes = art.findall(".//Abstract/AbstractText")
        abstract = " ".join([(n.text or "").strip() for n in abs_nodes]).strip()
        arts.append(PubMedArticle(pmid=pmid, title=title, journal=journal, year=year, abstract=abstract))
    return arts

def cached_pubmed_fetch(drug_key: str, query: str) -> List[PubMedArticle]:
    qid = md5(query)
    cache_path = os.path.join(CACHE_DIR, f"{safe_filename(drug_key)}__{qid}.json")

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if raw and len(raw) > 0:
            return [PubMedArticle(**x) for x in raw]
        if not REFRESH_EMPTY_CACHE:
            return []
        # else refresh empty

    pmids = pubmed_esearch(query, retmax=PUBMED_MAX_PMIDS)
    arts: List[PubMedArticle] = []
    for i in range(0, len(pmids), EFETCH_BATCH):
        arts.extend(pubmed_efetch(pmids[i:i+EFETCH_BATCH]))

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump([a.__dict__ for a in arts], f, ensure_ascii=False, indent=2)

    return arts


# ======================
# RAG retrieval
# ======================
def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[\.\?\!])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]

def build_rag_context(articles: List[PubMedArticle], query: str) -> Dict[str, Any]:
    docs = [a for a in articles if (a.title or a.abstract)]
    if not docs:
        return {"top_articles": [], "top_sentences": []}

    corpus, meta = [], []
    for a in docs:
        corpus.append(f"{a.title}\n{a.abstract}".strip())
        meta.append(a)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=50000)
    try:
        X = vectorizer.fit_transform(corpus)
    except ValueError:
        return {"top_articles": [], "top_sentences": []}

    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, X)[0]
    idx = sims.argsort()[::-1][:TOP_K_DOCS]

    top_articles = []
    sentence_pool = []
    for i in idx:
        a = meta[i]
        top_articles.append({
            "pmid": a.pmid, "title": a.title, "journal": a.journal, "year": a.year,
            "abstract": a.abstract, "score": float(sims[i]),
        })
        for s in split_sentences((a.abstract or "")[:4000]):
            sentence_pool.append((s, a.pmid, a.title))

    if not sentence_pool:
        return {"top_articles": top_articles, "top_sentences": []}

    sent_texts = [s for s,_,_ in sentence_pool]
    S = vectorizer.transform(sent_texts)
    ss = cosine_similarity(qv, S)[0]
    sidx = ss.argsort()[::-1][:TOP_K_SENTENCES]

    top_sentences = []
    for j in sidx:
        s, pmid, title = sentence_pool[j]
        top_sentences.append({"pmid": pmid, "from_title": title, "sentence": s, "score": float(ss[j])})

    return {"top_articles": top_articles, "top_sentences": top_sentences}


# ======================
# Ollama structured output + fallback
# ======================
STRUCT_SCHEMA = {
  "type": "object",
  "properties": {
    "drug": {"type":"string"},
    "target_disease": {"type":"string"},
    "repurpose_rationale": {"type":"string"},
    "proposed_mechanisms": {"type":"array","items":{"type":"string"}},
    "supporting_evidence": {
      "type":"array",
      "items":{
        "type":"object",
        "properties":{
          "pmid":{"type":"string"},
          "claim":{"type":"string"},
          "evidence_snippet":{"type":"string"}
        },
        "required":["pmid","claim","evidence_snippet"]
      }
    },
    "key_risks": {"type":"array","items":{"type":"string"}},
    "recommended_next_steps": {"type":"array","items":{"type":"string"}},
    "confidence": {"type":"string","enum":["HIGH","MED","LOW"]}
  },
  "required":["drug","target_disease","repurpose_rationale","proposed_mechanisms","supporting_evidence","key_risks","recommended_next_steps","confidence"]
}

MECH_KEYWORDS = [
    "lox-1","olr1","oxldl","cholesterol efflux","abca1","abcg1","hdl","apoa-i",
    "sirt1","ampk","enos","vcam","icam","nf-kb","nlrp3","il-1","il-6","tnf",
    "angiogenesis","hgf","vegf","perfusion","ischemia","inflammation","oxidative stress"
]

def ollama_chat(messages: List[Dict[str, str]], fmt=None, temperature: float = 0.2) -> str:
    url = f"{OLLAMA_HOST}/api/chat"
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "options": {"temperature": temperature, "num_predict": 700},
        "stream": False,
    }
    if fmt is not None:
        payload["format"] = fmt
    r = requests.post(url, json=payload, timeout=OLLAMA_TIMEOUT)
    r.raise_for_status()
    return r.json()["message"]["content"]

def try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None

def fallback_structured(drug: str, target_disease: str, snips: List[Dict[str,Any]]) -> Dict[str,Any]:
    text = " ".join([(s.get("sentence","") or "") for s in (snips or [])]).lower()
    mechs=[]
    for k in MECH_KEYWORDS:
        if k.lower() in text and k not in mechs:
            mechs.append(k)
    mechs = mechs[:6]

    se=[]
    for x in (snips or [])[:6]:
        pmid=str(x.get("pmid","")).strip()
        sent=(x.get("sentence","") or "").strip()
        if pmid and sent:
            se.append({"pmid":pmid,"claim":"Evidence sentence from abstract (needs human interpretation).","evidence_snippet":sent[:260]})

    conf = "LOW" if len(se) < 3 else "MED"
    return {
        "drug": drug,
        "target_disease": target_disease,
        "repurpose_rationale": "LLM JSON failed; using fallback extracted snippets/keywords. Please review supporting evidence.",
        "proposed_mechanisms": mechs,
        "supporting_evidence": se,
        "key_risks": [],
        "recommended_next_steps": [
            "Review evidence snippets; refine hypothesis (target/pathway/cell type).",
            "If needed, add alias overrides and rerun; or use a larger model."
        ],
        "confidence": conf
    }

def llm_structured_summary(drug: str, trial_block: str, rag: Dict[str, Any], target_disease: str) -> Tuple[Dict[str, Any], str, str]:
    snips = rag.get("top_sentences", [])[:MAX_SNIPPETS_FOR_LLM]
    compact=[]
    for x in snips:
        sent=(x.get("sentence","") or "").strip()[:MAX_SNIPPET_CHARS]
        compact.append(f"PMID:{x.get('pmid','')} | {sent}")
    snip_text = "\n".join([f"- {c}" for c in compact]) if compact else "(no snippets)"
    trial_block = (trial_block or "")[:MAX_TRIAL_BLOCK_CHARS]

    prompt = f"""
ONLY use the provided snippets. Do not guess.

DRUG: {drug}
TARGET_DISEASE: {target_disease}

CTGOV_NEGATIVE_EVIDENCE:
{trial_block}

PUBMED_SNIPPETS:
{snip_text}

Return JSON that matches the schema (and cite PMID in supporting_evidence):
{json.dumps(STRUCT_SCHEMA, ensure_ascii=False)}
""".strip()

    messages = [{"role":"user","content":prompt}]
    raw = ""

    # 1) schema
    try:
        raw = ollama_chat(messages, fmt=STRUCT_SCHEMA, temperature=0.2)
        obj = try_parse_json(raw)
        if isinstance(obj, dict) and obj.get("drug"):
            return obj, raw, "schema"
    except Exception:
        pass

    # 2) json
    try:
        raw2 = ollama_chat(messages, fmt="json", temperature=0.1)
        obj = try_parse_json(raw2)
        if isinstance(obj, dict) and obj.get("drug"):
            obj.setdefault("target_disease", target_disease)
            obj.setdefault("proposed_mechanisms", [])
            obj.setdefault("supporting_evidence", [])
            obj.setdefault("key_risks", [])
            obj.setdefault("recommended_next_steps", [])
            obj.setdefault("confidence", "LOW")
            return obj, raw2, "json"
        raw = raw2
    except Exception:
        pass

    fb = fallback_structured(drug, target_disease, snips)
    return fb, raw, "fallback"


# ======================
# Alias builder & queries
# ======================
def build_aliases(canon: str, trial_rows: pd.DataFrame, overrides: Optional[Dict[str,List[str]]]) -> List[str]:
    aliases=set()
    if canon:
        aliases.add(canon)

    for col in ["drug_raw","drug_normalized"]:
        if col in trial_rows.columns:
            for v in trial_rows[col].dropna().astype(str).tolist():
                v=v.strip()
                if v:
                    aliases.add(v)

    if overrides and canon.lower() in overrides:
        for a in overrides[canon.lower()]:
            if a and str(a).strip():
                aliases.add(str(a).strip())

    cleaned=[]
    for a in aliases:
        aa=str(a).strip().strip('"').strip("'").strip()
        if is_bad_alias(aa):
            continue
        cleaned.append(aa)

        # parenthetical token
        m = re.search(r"\(([^)]+)\)", aa)
        if m:
            token=m.group(1).strip()
            if token and (not is_bad_alias(token)):
                cleaned.append(token)

        compact = re.sub(r"[\-\s]+", "", aa)
        if compact and compact != aa and (not is_bad_alias(compact)):
            cleaned.append(compact)

        simple = re.sub(r"[^A-Za-z0-9\- ]+", "", aa).strip()
        if simple and (not is_bad_alias(simple)):
            cleaned.append(simple)

    cleaned = sorted(set(cleaned), key=lambda x: (-len(x), x.lower()))
    return cleaned[:18]

def build_pubmed_queries(drug_aliases: List[str], nct_ids: List[str]) -> Dict[str,str]:
    alias_terms=[]
    for a in drug_aliases:
        a = str(a).replace('"','').strip()
        if not a:
            continue
        alias_terms.append(f"\"{a}\"[Title/Abstract]")
    alias_or = "(" + " OR ".join(alias_terms) + ")" if alias_terms else ""

    q_alias_disease = f"{alias_or} AND ({DISEASE_TERMS})" if alias_or else ""
    q_alias_mech    = f"{alias_or} AND ({MECH_TERMS})" if alias_or else ""
    q_alias_only    = f"{alias_or}" if alias_or else ""

    nct_terms=[f"{n}[All Fields]" for n in nct_ids[:6] if str(n).strip()]
    q_nct = "(" + " OR ".join(nct_terms) + ")" if nct_terms else ""

    return {"alias_disease": q_alias_disease, "alias_mech": q_alias_mech, "nct_only": q_nct, "alias_only": q_alias_only}


# ======================
# Markdown rendering (includes QC summary)
# ======================
def render_md(dossier: Dict[str, Any]) -> str:
    drug = dossier.get("drug","")
    target = dossier.get("target_disease","")
    trials = dossier.get("trial_negative_evidence", [])
    rag_top = (dossier.get("pubmed_rag", {}) or {}).get("top_articles", [])
    llm = dossier.get("llm_structured", {}) if isinstance(dossier.get("llm_structured"), dict) else {}
    qc = dossier.get("qc", {}) if isinstance(dossier.get("qc"), dict) else {}

    lines=[]
    lines.append(f"# {drug}\n\n**Target disease:** {target}\n")
    lines.append("## QC summary")
    lines.append(f"- topic_match_ratio: {qc.get('topic_match_ratio','')}")
    lines.append(f"- topic_mismatch: {qc.get('topic_mismatch','')}")
    lines.append(f"- removed_evidence_count: {qc.get('removed_evidence_count','')}")
    lines.append(f"- supporting_evidence_after_qc: {qc.get('supporting_evidence_count_after_qc','')}")
    lines.append(f"- qc_reasons: {qc.get('qc_reasons','')}")
    lines.append("")

    lines.append("## ClinicalTrials negative evidence")
    for t in trials:
        lines.append(f"- **{t.get('nctId','')}** | {t.get('briefTitle','')}")
        lines.append(f"  - Condition: {t.get('conditions','')}")
        lines.append(f"  - Phase: {t.get('phase','')}; Sponsor: {t.get('leadSponsor','')}")
        lines.append(f"  - Primary outcome: {t.get('primary_outcome_title','')}")
        lines.append(f"  - p-values: {t.get('primary_outcome_pvalues','')}")
        if t.get("ctgov_url"):
            lines.append(f"  - Link: {t.get('ctgov_url')}")

    lines.append("\n## PubMed top abstracts (RAG)")
    for a in rag_top[:8]:
        lines.append(f"- PMID:{a.get('pmid','')} | {a.get('title','')} ({a.get('year','')})")
        if a.get("abstract"):
            lines.append(f"  - Abstract: {a.get('abstract','')[:420].strip()}...")

    lines.append(f"\n## Structured summary ({OLLAMA_MODEL})")
    lines.append(f"**Confidence:** {llm.get('confidence','LOW')} (mode={dossier.get('llm_mode','')})\n")
    lines.append("**Repurpose rationale**\n" + llm.get("repurpose_rationale","") + "\n")
    lines.append("**Proposed mechanisms**")
    for m in (llm.get("proposed_mechanisms", []) or []):
        lines.append(f"- {m}")
    lines.append("\n**Supporting evidence (after QC)**")
    for ev in (llm.get("supporting_evidence", []) or []):
        lines.append(f"- PMID:{ev.get('pmid','')} | {ev.get('claim','')}")
        lines.append(f"  - Evidence: {ev.get('evidence_snippet','')}")
    return "\n".join(lines).strip() + "\n"


# ======================
# Main
# ======================
def main():
    ensure_dirs()

    summ = pd.read_csv(NEG_SUMMARY_CSV)
    neg  = pd.read_csv(NEG_TRIALS_CSV)

    overrides = None
    if ALIAS_OVERRIDE_CSV and os.path.exists(ALIAS_OVERRIDE_CSV):
        ov = pd.read_csv(ALIAS_OVERRIDE_CSV)
        overrides = {}
        if "canonical_name" in ov.columns and "aliases" in ov.columns:
            for _, r in ov.iterrows():
                k = str(r["canonical_name"]).strip().lower()
                aliases = [x.strip() for x in str(r["aliases"]).split(";") if x.strip()]
                overrides[k] = aliases

    if not {"drug_id","canonical_name"}.issubset(set(summ.columns)):
        raise ValueError("negative_drug_summary.csv must contain drug_id, canonical_name")

    # canonicalize negative trial rows for join
    if "drug_raw" in neg.columns:
        neg["_canon"] = neg["drug_raw"].astype(str).apply(canonicalize_name)
    elif "drug_normalized" in neg.columns:
        neg["_canon"] = neg["drug_normalized"].astype(str).apply(canonicalize_name)
    else:
        raise ValueError("poolA_negative_drug_level.csv needs drug_raw or drug_normalized")

    if "ctgov_url" not in neg.columns and "nctId" in neg.columns:
        neg["ctgov_url"] = "https://clinicaltrials.gov/study/" + neg["nctId"].astype(str).str.strip()

    rows_rank=[]
    rows_manual=[]

    for _, row in tqdm(summ.iterrows(), total=len(summ), desc="Step6 (best+QC)"):
        drug_id = str(row["drug_id"]).strip()
        canon = str(row["canonical_name"]).strip()
        if not canon:
            continue

        key = f"{drug_id}__{safe_filename(canon)}"
        out_json = os.path.join(OUT_JSON_DIR, f"{key}.json")
        out_md   = os.path.join(OUT_MD_DIR,   f"{key}.md")

        # Resume if exists and not FORCE_REBUILD
        if (not FORCE_REBUILD) and os.path.exists(out_json) and os.path.exists(out_md):
            with open(out_json, "r", encoding="utf-8") as f:
                existing = json.load(f)
            pubmed_total = int(existing.get("pubmed_total_articles", 0) or 0)
            rag_cnt = len((existing.get("pubmed_rag", {}) or {}).get("top_sentences", []) or [])
            llm_mode = str(existing.get("llm_mode",""))
            conf = str((existing.get("llm_structured", {}) or {}).get("confidence","LOW")).upper()
            if conf not in {"HIGH","MED","LOW"}:
                conf = "LOW"
            rows_rank.append({
                "drug_id": drug_id, "canonical_name": canon,
                "pubmed_total_articles": pubmed_total, "rag_top_sentences": rag_cnt,
                "llm_confidence": conf, "llm_mode": llm_mode,
                "aliases_used": "; ".join((existing.get("aliases_used", []) or [])[:10]),
                "nct_ids": "; ".join((existing.get("nct_ids", []) or [])[:6]),
                "status": "LOADED_EXISTING",
                "dossier_json": out_json, "dossier_md": out_md, "error": ""
            })
            # Manual row if QC/thin/low
            qc = existing.get("qc", {}) if isinstance(existing.get("qc"), dict) else {}
            topic_mismatch = bool(qc.get("topic_mismatch", False))
            removed = int(qc.get("removed_evidence_count", 0) or 0)
            se_cnt = int(qc.get("supporting_evidence_count_after_qc", 0) or 0)
            if topic_mismatch or removed > 0 or se_cnt < MIN_SUPPORT_EVIDENCE_AFTER_QC or conf == "LOW" or pubmed_total < 6 or rag_cnt < 4:
                rows_manual.append({
                    "drug_id": drug_id, "canonical_name": canon,
                    "reason": ";".join([x for x in [
                        "topic_mismatch" if topic_mismatch else "",
                        "removed_bad_evidence" if removed > 0 else "",
                        "weak_supporting_evidence" if se_cnt < MIN_SUPPORT_EVIDENCE_AFTER_QC else "",
                        "conf_LOW" if conf == "LOW" else "",
                        "thin_pubmed" if pubmed_total < 6 else "",
                        "thin_rag" if rag_cnt < 4 else "",
                    ] if x]),
                    "suggestion": "Open dossier_md; verify evidence attribution & topic; add alias overrides if needed.",
                    "dossier_md": out_md
                })
            continue

        try:
            tr = neg[neg["_canon"].str.lower() == canon.lower()].copy()
            nct_ids = sorted(set(tr["nctId"].dropna().astype(str).str.strip().tolist())) if "nctId" in tr.columns else []

            aliases = build_aliases(canon, tr, overrides)
            alias_tokens = build_alias_tokens(aliases)
            queries = build_pubmed_queries(aliases, nct_ids)

            # Fetch strategy: do NOT always run alias_only
            articles=[]
            for qname in ["alias_disease","alias_mech","nct_only"]:
                q = queries.get(qname,"")
                if q and q.strip():
                    articles.extend(cached_pubmed_fetch(key, q))

            # de-dup
            seen=set()
            uniq=[]
            for a in articles:
                if a.pmid and a.pmid not in seen:
                    seen.add(a.pmid)
                    uniq.append(a)

            # Only if recall is low, add alias_only
            if len(uniq) < ALIAS_ONLY_TRIGGER_MIN_PMIDS:
                q = queries.get("alias_only","")
                if q and q.strip():
                    more = cached_pubmed_fetch(key, q)
                    for a in more:
                        if a.pmid and a.pmid not in seen:
                            seen.add(a.pmid)
                            uniq.append(a)

            # Trial evidence block
            trial_evidence=[]
            trial_lines=[]
            for _, t in tr.iterrows():
                trial_evidence.append({
                    "nctId": str(t.get("nctId","")),
                    "briefTitle": str(t.get("briefTitle","")),
                    "conditions": str(t.get("conditions","")),
                    "phase": str(t.get("phase","")),
                    "leadSponsor": str(t.get("leadSponsor","")),
                    "primary_outcome_title": str(t.get("primary_outcome_title","")),
                    "primary_outcome_pvalues": str(t.get("primary_outcome_pvalues","")),
                    "ctgov_url": str(t.get("ctgov_url","")),
                })
                trial_lines.append(f"- {t.get('nctId','')} | outcome: {t.get('primary_outcome_title','')} | pvals: {t.get('primary_outcome_pvalues','')}")
            trial_block = ("\n".join(trial_lines) if trial_lines else "(no CT.gov negative evidence)")[:MAX_TRIAL_BLOCK_CHARS]

            # RAG
            rag_query = f"{canon} {TARGET_DISEASE} {MECH_TERMS}"
            rag = build_rag_context(uniq, rag_query)

            # LLM
            llm_json, llm_raw, llm_mode = llm_structured_summary(canon, trial_block, rag, TARGET_DISEASE)
            conf = str(llm_json.get("confidence","LOW")).upper().strip()
            if conf not in {"HIGH","MED","LOW"}:
                conf = "LOW"
                llm_json["confidence"] = "LOW"

            # QC-2 topic mismatch
            top_sents = rag.get("top_sentences", []) or []
            tmr = topic_match_ratio(top_sents)
            topic_mismatch = (len(top_sents) >= 4 and tmr < TOPIC_MATCH_MIN_RATIO)

            # QC-1 evidence attribution
            removed = 0
            kept=[]
            for ev in (llm_json.get("supporting_evidence", []) or []):
                snip = str(ev.get("evidence_snippet","") or "")
                pmid = str(ev.get("pmid","") or "").strip()
                if not snip or not pmid:
                    removed += 1
                    continue
                if not snippet_mentions_alias(snip, alias_tokens):
                    removed += 1
                    continue
                kept.append(ev)
            llm_json["supporting_evidence"] = kept
            se_cnt = len(kept)

            qc_reasons=[]
            if removed > 0:
                qc_reasons.append("removed_bad_evidence")
            if topic_mismatch:
                qc_reasons.append("topic_mismatch")
            if se_cnt < MIN_SUPPORT_EVIDENCE_AFTER_QC:
                qc_reasons.append("weak_supporting_evidence")

            if qc_reasons:
                llm_json["confidence"] = "LOW"
                conf = "LOW"

            dossier = {
                "drug_id": drug_id,
                "drug": canon,
                "target_disease": TARGET_DISEASE,
                "aliases_used": aliases,
                "nct_ids": nct_ids,
                "pubmed_queries": queries,
                "pubmed_total_articles": len(uniq),
                "trial_negative_evidence": trial_evidence,
                "pubmed_rag": rag,
                "llm_structured": llm_json,
                "llm_raw": llm_raw,
                "llm_mode": llm_mode,
                "qc": {
                    "topic_match_ratio": round(tmr, 4),
                    "topic_mismatch": topic_mismatch,
                    "removed_evidence_count": removed,
                    "supporting_evidence_count_after_qc": se_cnt,
                    "qc_reasons": qc_reasons
                },
                "model": {"provider":"ollama","model": OLLAMA_MODEL},
                "run_meta": {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "refresh_empty_cache": REFRESH_EMPTY_CACHE,
                    "force_rebuild": FORCE_REBUILD,
                    "alias_only_trigger_min_pmids": ALIAS_ONLY_TRIGGER_MIN_PMIDS,
                    "topic_match_min_ratio": TOPIC_MATCH_MIN_RATIO
                }
            }

            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(dossier, f, ensure_ascii=False, indent=2)
            with open(out_md, "w", encoding="utf-8") as f:
                f.write(render_md(dossier))

            rag_cnt = len(rag.get("top_sentences", []) or [])

            rows_rank.append({
                "drug_id": drug_id, "canonical_name": canon,
                "pubmed_total_articles": len(uniq), "rag_top_sentences": rag_cnt,
                "llm_confidence": conf, "llm_mode": llm_mode,
                "aliases_used": "; ".join(aliases[:10]),
                "nct_ids": "; ".join(nct_ids[:6]),
                "status": "OK",
                "dossier_json": out_json, "dossier_md": out_md, "error": ""
            })

            # manual queue trigger
            thin = (len(uniq) < 6) or (rag_cnt < 4)
            need_alias = (len(uniq) == 0 and overrides is None)
            if llm_mode == "fallback" or thin or conf == "LOW" or need_alias or qc_reasons:
                rows_manual.append({
                    "drug_id": drug_id,
                    "canonical_name": canon,
                    "reason": ";".join([x for x in [
                        "LLM_fallback" if llm_mode=="fallback" else "",
                        "thin_pubmed" if len(uniq) < 6 else "",
                        "thin_rag" if rag_cnt < 4 else "",
                        "conf_LOW" if conf == "LOW" else "",
                        "need_alias_override" if need_alias else "",
                        *qc_reasons
                    ] if x]),
                    "suggestion": "Open dossier_md; verify attribution/topic; add alias overrides if needed.",
                    "dossier_md": out_md
                })

            append_log({"drug_id": drug_id, "drug": canon, "status": "OK", "pubmed": len(uniq),
                        "sentences": rag_cnt, "conf": conf, "mode": llm_mode, "qc": qc_reasons})

        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            rows_rank.append({
                "drug_id": drug_id, "canonical_name": canon,
                "pubmed_total_articles": "", "rag_top_sentences": "", "llm_confidence": "",
                "llm_mode": "", "aliases_used": "", "nct_ids": "", "status": "FAILED",
                "dossier_json": "", "dossier_md": "", "error": err
            })
            rows_manual.append({
                "drug_id": drug_id, "canonical_name": canon,
                "reason": f"EXCEPTION:{err}", "suggestion": "Check ollama/network/NCBI; rerun.", "dossier_md": ""
            })
            append_log({"drug_id": drug_id, "drug": canon, "status": "FAILED", "error": err})
            continue

    # Always write headers
    rank_cols = ["drug_id","canonical_name","pubmed_total_articles","rag_top_sentences","llm_confidence","llm_mode",
                 "aliases_used","nct_ids","status","dossier_json","dossier_md","error"]
    manual_cols = ["drug_id","canonical_name","reason","suggestion","dossier_md"]

    pd.DataFrame(rows_rank, columns=rank_cols).to_csv(RANK_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_manual, columns=manual_cols).to_csv(MANUAL_CSV, index=False, encoding="utf-8-sig")

    print("DONE Step6 best+QC:")
    print(" -", RANK_CSV)
    print(" -", MANUAL_CSV)
    print(" - dossiers:", OUT_JSON_DIR, OUT_MD_DIR)
    print("Model:", OLLAMA_MODEL)
    print("FORCE_REBUILD:", FORCE_REBUILD, "| REFRESH_EMPTY_CACHE:", REFRESH_EMPTY_CACHE, "| alias_only_trigger:", ALIAS_ONLY_TRIGGER_MIN_PMIDS)
    if overrides is None:
        print("NOTE: No alias override file found. Optional:", ALIAS_OVERRIDE_CSV)

if __name__ == "__main__":
    main()
