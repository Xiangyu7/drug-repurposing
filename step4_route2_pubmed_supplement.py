import time, re
import requests
import pandas as pd
from xml.etree import ElementTree as ET

LOW_IN = "ai_labels_ctgov_structured.csv"
OUT_PUBMED = "ai_labels_pubmed_supplement.csv"

NCBI_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_EFETCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TIMEOUT = 30
SLEEP = 0.34  # 对NCBI稍微温柔点

NEG_HINTS = [
    r"did not meet (the )?primary endpoint",
    r"failed to meet (the )?primary endpoint",
    r"no significant (difference|benefit)",
    r"not statistically significant",
    r"lack of efficacy",
    r"futility",
]
POS_HINTS = [
    r"met (the )?primary endpoint",
    r"significantly (reduced|improved|increased)",
    r"superior to placebo",
]

def esearch_pubmed(term: str, retmax: int = 5):
    params = {"db":"pubmed","term":term,"retmode":"xml","retmax":str(retmax)}
    max_retries = 3
    for attempt in range(max_retries):
        try:
            r = requests.get(NCBI_ESEARCH, params=params, timeout=TIMEOUT)
            r.raise_for_status()
            root = ET.fromstring(r.text)
            ids = [e.text for e in root.findall(".//IdList/Id") if e.text]
            return ids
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

def efetch_abstract(pmids):
    if not pmids:
        return ""
    params = {"db":"pubmed","id":",".join(pmids),"retmode":"xml"}
    max_retries = 3
    for attempt in range(max_retries):
        try:
            r = requests.get(NCBI_EFETCH, params=params, timeout=TIMEOUT)
            r.raise_for_status()
            return r.text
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

def extract_text_from_pubmed_xml(xml_text: str) -> str:
    try:
        root = ET.fromstring(xml_text)
    except:
        return ""
    parts = []
    for art in root.findall(".//PubmedArticle"):
        # Title
        t = art.findtext(".//ArticleTitle") or ""
        if t: parts.append(t)
        # Abstract
        for ab in art.findall(".//AbstractText"):
            if ab.text: parts.append(ab.text)
    return "\n".join(parts)

def decide_from_text(text: str):
    t = text.lower()
    neg = any(re.search(p, t) for p in NEG_HINTS)
    pos = any(re.search(p, t) for p in POS_HINTS)
    if neg and not pos:
        return "N", "NEGATIVE", "MED"
    if pos and not neg:
        return "Y", "POSITIVE", "MED"
    if neg and pos:
        return "U", "MIXED", "LOW"
    return "U", "UNCLEAR", "LOW"

def main():
    df = pd.read_csv(LOW_IN)
    # 只对 ctgov 仍LOW的做pubmed
    df = df[df["ai_confidence_ctgov"].isin(["LOW"])].copy()

    out_rows = []
    for _, r in df.iterrows():
        nct = str(r["nctId"]).strip()
        # 用NCT号检索最稳
        pmids = esearch_pubmed(nct, retmax=5)
        time.sleep(SLEEP)
        xml = efetch_abstract(pmids)
        time.sleep(SLEEP)
        text = extract_text_from_pubmed_xml(xml)

        pem, label, conf = decide_from_text(text)
        out_rows.append({
            "nctId": nct,
            "pubmed_pmids": ",".join(pmids),
            "primary_endpoint_met_pubmed": pem,
            "outcome_label_pubmed": label,
            "ai_confidence_pubmed": conf,
            "notes_pubmed": f"PubMed search by NCTId; pmids={','.join(pmids)}"
        })

    out = pd.DataFrame(out_rows)
    out.to_csv(OUT_PUBMED, index=False, encoding="utf-8-sig")
    print("DONE:", OUT_PUBMED)

if __name__ == "__main__":
    main()
