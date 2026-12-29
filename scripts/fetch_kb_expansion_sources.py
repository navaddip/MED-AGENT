"""Fetch verified public-domain and CC-BY medical educational sources to expand KB coverage.

Preserves all existing NLM-HT-01..16, LEGACY-ENCY-01..02, and PROJ-EDU-01 entries in
`knowledge_base/source_registry.csv` without scraping copyrighted A.D.A.M. `/ency/` pages
or non-derivative/non-commercial PMC licenses (CC BY-NC / CC BY-ND are rejected).
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.fetch_nlm_health_topics import (
    NLM_ENDPOINT,
    REGISTRY_COLUMNS,
    RAW_DOCS_DIR,
    REGISTRY_CSV,
    fetch_topic_xml,
)

EXPANDED_REGISTRY_COLUMNS = tuple(REGISTRY_COLUMNS) + ("coverage_role",)

# Additional public-domain MedlinePlus Health Topics (XML web service, 17 U.S.C. 105)
EXTRA_NLM_SPECS: list[dict[str, Any]] = [
    {
        "source_id": "NLM-HT-17",
        "filename": "asbestos_nlm_topic.txt",
        "search_term": "asbestos",
        "expected_url": "https://medlineplus.gov/asbestos.html",
        "disease_classes": [("Pleural_Thickening", "related")],
        "verification_notes": "NLM Health Topic covering inhaled asbestos fibers, pleural plaques, asbestosis, and mesothelioma risk.",
    },
    {
        "source_id": "NLM-HT-18",
        "filename": "tuberculosis_nlm_topic.txt",
        "search_term": "tuberculosis",
        "expected_url": "https://medlineplus.gov/tuberculosis.html",
        "disease_classes": [
            ("Infiltration", "related"),
            ("Consolidation", "related"),
            ("Nodule", "related"),
        ],
        "verification_notes": "NLM Health Topic on pulmonary TB lung infection, granulomas, and chest X-ray spot/infiltrate screening.",
    },
    {
        "source_id": "NLM-HT-19",
        "filename": "sarcoidosis_nlm_topic.txt",
        "search_term": "sarcoidosis",
        "expected_url": "https://medlineplus.gov/sarcoidosis.html",
        "disease_classes": [
            ("Nodule", "related"),
            ("Infiltration", "related"),
            ("Mass", "related"),
        ],
        "verification_notes": "NLM Health Topic on pulmonary/chest lymph-node granulomas (nodules/enlarged nodes) and interstitial lung involvement.",
    },
    {
        "source_id": "NLM-HT-20",
        "filename": "respiratory_failure_nlm_topic.txt",
        "search_term": "respiratory failure",
        "expected_url": "https://medlineplus.gov/respiratoryfailure.html",
        "disease_classes": [("Edema", "related"), ("Infiltration", "related")],
        "verification_notes": "NLM Health Topic on hypoxemic respiratory failure involving alveolar fluid accumulation, ARDS, and pneumonia.",
    },
]

# Federal Government Public Domain HTML pages (NHLBI / NCI)
GOV_HTML_SPECS: list[dict[str, Any]] = [
    {
        "source_id": "NHLBI-PD-01",
        "filename": "ards_nhlbi_public_domain.txt",
        "title": "Acute Respiratory Distress Syndrome (ARDS) Overview, Causes, and Diagnosis",
        "publisher": "National Heart, Lung, and Blood Institute (NHLBI), NIH",
        "canonical_url": "https://www.nhlbi.nih.gov/health/ards",
        "urls": [
            "https://www.nhlbi.nih.gov/health/ards",
            "https://www.nhlbi.nih.gov/health/ards/causes",
            "https://www.nhlbi.nih.gov/health/ards/diagnosis",
        ],
        "permission_status": "public_domain_us_gov_nih_nhlbi",
        "attribution": "Credit National Heart, Lung, and Blood Institute (NHLBI), National Institutes of Health (U.S. Government Public Domain, 17 U.S.C. 105).",
        "disease_classes": [
            ("Edema", "direct"),
            ("Infiltration", "related"),
            ("Consolidation", "related"),
        ],
        "verification_notes": "Direct federal NIH/NHLBI educational resource on noncardiogenic alveolar fluid buildup (pulmonary edema / ARDS) and chest X-ray diagnosis.",
    },
    {
        "source_id": "NHLBI-PD-02",
        "filename": "pneumonia_diagnosis_nhlbi_public_domain.txt",
        "title": "Pneumonia Causes and Diagnosis",
        "publisher": "National Heart, Lung, and Blood Institute (NHLBI), NIH",
        "canonical_url": "https://www.nhlbi.nih.gov/health/pneumonia/diagnosis",
        "urls": [
            "https://www.nhlbi.nih.gov/health/pneumonia/causes",
            "https://www.nhlbi.nih.gov/health/pneumonia/diagnosis",
        ],
        "permission_status": "public_domain_us_gov_nih_nhlbi",
        "attribution": "Credit National Heart, Lung, and Blood Institute (NHLBI), National Institutes of Health (U.S. Government Public Domain, 17 U.S.C. 105).",
        "disease_classes": [
            ("Pneumonia", "direct"),
            ("Consolidation", "related"),
            ("Infiltration", "related"),
        ],
        "verification_notes": "Direct NIH/NHLBI resource explaining air sacs filling with fluid/pus (airspace consolidation) and chest X-ray pneumonia diagnosis.",
    },
    {
        "source_id": "NCI-PDQ-01",
        "filename": "lung_cancer_screening_pdq_nci.txt",
        "title": "Lung Cancer Screening (PDQ) - Patient Version",
        "publisher": "National Cancer Institute (NCI), NIH",
        "canonical_url": "https://www.cancer.gov/types/lung/patient/lung-screening-pdq",
        "urls": [
            "https://www.cancer.gov/types/lung/patient/lung-screening-pdq",
        ],
        "permission_status": "public_domain_us_gov_nih_nci",
        "attribution": "Credit National Cancer Institute (NCI), NIH — NCI text is free of copyright per https://www.cancer.gov/policies/copyright-reuse.",
        "disease_classes": [
            ("Nodule", "related"),
            ("Mass", "related"),
        ],
        "verification_notes": "U.S. Gov NCI PDQ explanation of lung screening tests (chest X-ray vs low-dose CT), abnormal lung spots/nodules, and false-positive risks.",
    },
]

# Verified Peer-Reviewed Open Access PMC articles with PURE CC BY 2.0/4.0 (NO NC, NO ND)
PMC_CCBY_SPECS: list[dict[str, Any]] = [
    {
        "source_id": "PMC-CCBY-01",
        "pmcid": "5579422",
        "filename": "cardiomegaly_ctr_radiography_pmc5579422.txt",
        "canonical_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5579422/",
        "include_sections": ("introduction", "discussion", "conclusion"),
        "disease_classes": [("Cardiomegaly", "direct")],
        "verification_notes": "Verified pure CC BY 2.0 radiographic study defining PA chest X-ray Cardiothoracic Ratio (CTR > 0.50) and Transverse Cardiac Diameter for cardiomegaly.",
    },
    {
        "source_id": "PMC-CCBY-02",
        "pmcid": "13051549",
        "filename": "pulmonary_edema_imaging_pmc13051549.txt",
        "canonical_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC13051549/",
        "include_sections": (
            "introduction",
            "pressure imbalance",
            "acute lung edema",
            "negative-pressure",
            "vascular permeability",
            "diffuse alveolar damage",
            "uremic",
            "mixed-mechanism",
            "neurogenic",
            "reexpansion",
        ),
        "disease_classes": [
            ("Edema", "direct"),
            ("Consolidation", "related"),
        ],
        "verification_notes": "Verified pure CC BY 4.0 pictorial essay covering cardiogenic vs noncardiogenic/permeability pulmonary edema imaging mechanisms.",
    },
    {
        "source_id": "PMC-CCBY-03",
        "pmcid": "2553409",
        "filename": "diffuse_pleural_thickening_pmc2553409.txt",
        "canonical_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC2553409/",
        "include_sections": (
            "introduction",
            "aetiology",
            "pathogenesis",
            "clinical findings",
            "pulmonary function",
            "imaging",
            "associated features",
            "differential diagnosis",
            "management",
            "conclusion",
        ),
        "disease_classes": [("Pleural_Thickening", "direct")],
        "verification_notes": "Verified pure CC BY 2.0 comprehensive clinical and CXR/CT imaging review of diffuse pleural thickening vs pleural plaques.",
    },
    {
        "source_id": "PMC-CCBY-04",
        "pmcid": "6612134",
        "filename": "pleural_thickening_cxr_screening_pmc6612134.txt",
        "canonical_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC6612134/",
        "include_sections": ("background", "discussion", "conclusion"),
        "disease_classes": [("Pleural_Thickening", "direct")],
        "verification_notes": "Verified pure CC BY 4.0 large screening CXR study characterizing pulmonary apical cap and pleural thickening prevalence.",
    },
    {
        "source_id": "PMC-CCBY-05",
        "pmcid": "6024675",
        "filename": "consolidation_copd_pmc6024675.txt",
        "canonical_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC6024675/",
        "include_sections": (
            "definitions",
            "exacerbation or pneumonia",
            "importance of consolidation",
            "different therapy",
            "summary",
        ),
        "disease_classes": [
            ("Consolidation", "direct"),
            ("Pneumonia", "related"),
            ("Emphysema", "related"),
        ],
        "verification_notes": "Verified pure CC BY 4.0 clinical review analyzing radiographic consolidation visible on CXR in pneumonia vs COPD exacerbation.",
    },
    {
        "source_id": "PMC-CCBY-06",
        "pmcid": "4938621",
        "filename": "solitary_pulmonary_nodule_pmc4938621.txt",
        "canonical_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4938621/",
        "include_sections": ("introduction", "discussion", "conclusions"),
        "disease_classes": [
            ("Nodule", "direct"),
            ("Mass", "related"),
        ],
        "verification_notes": "Verified pure CC BY 4.0 clinical cohort study on CXR vs CT detection, benign/malignant follow-up, and management of solitary pulmonary nodules.",
    },
    {
        "source_id": "PMC-CCBY-07",
        "pmcid": "13045688",
        "filename": "cxr_lung_cancer_nodule_mass_pmc13045688.txt",
        "canonical_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC13045688/",
        "include_sections": (
            "introduction",
            "detection of lung nodules",
            "fp cases",
            "image quality",
            "conclusion",
        ),
        "disease_classes": [
            ("Nodule", "direct"),
            ("Mass", "direct"),
        ],
        "verification_notes": "Verified pure CC BY 4.0 pictorial review covering CXR lung nodule/mass evaluation, anatomic blind spots, false positives, and projection quality.",
    },
]


def verify_pure_cc_by(license_href: str, license_text: str) -> str:
    """Strictly verify CC BY 2.0/2.5/3.0/4.0 without NC or ND restrictions."""
    combined = f"{license_href} {license_text}".lower()
    forbidden = ("by-nc", "by-nd", "nc-nd", "nc-sa", "noncommercial", "non-commercial", "noderivatives", "no-derivatives")
    if any(tok in combined for tok in forbidden):
        raise ValueError(f"Rejected restricted Creative Commons license: {license_href} | {license_text[:120]}")
    m = re.search(r"creativecommons\.org/licenses/by/(2\.0|2\.5|3\.0|4\.0)", combined)
    if m:
        return f"CC BY {m.group(1)}"
    if "creative commons attribution license" in combined:
        return "CC BY"
    raise ValueError(f"Unverified non-CC-BY license: {license_href} | {license_text[:120]}")


def _extract_gov_main_text(raw_html: str) -> str:
    """Extract clean article prose from NHLBI/NCI HTML while stripping site chrome."""
    main_m = re.search(r"<main[^>]*>(.*?)</main>", raw_html, flags=re.S | re.I)
    chunk = main_m.group(1) if main_m else raw_html
    chunk = re.sub(r"<(script|style|nav|aside|footer|header|form)[^>]*>.*?</\1>", " ", chunk, flags=re.S | re.I)
    chunk = re.sub(r"</(p|li|h\d|div|section|article|tr)>", "\n", chunk, flags=re.I)
    chunk = re.sub(r"<li[^>]*>", "\n- ", chunk, flags=re.I)
    chunk = re.sub(r"<[^>]+>", " ", chunk)
    chunk = html.unescape(chunk)
    chunk = re.sub(r"[ \t]+", " ", chunk)

    skip_exact = {
        "home",
        "menu",
        "health topics",
        "language switcher",
        "english",
        "español",
        "more information",
        "participate in a study",
        "fact sheet and handouts",
        "fact sheets and more",
        "research",
        "in this article",
        "go to health professional version",
        "on this page",
        "back to top",
        "what is screening?",
        "0",
        "-",
    }
    skip_substrings = (
        "executive order 14434",
        "super intelligence",
        "an official website of the united states government",
        "here’s how you know",
        "here's how you know",
        "participate in clinical trials",
        "last updated on",
        "enlarge anatomy",
    )

    clean_lines: list[str] = []
    seen_short: set[str] = set()
    for line in chunk.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low in skip_exact:
            continue
        if any(sub in low for sub in skip_substrings):
            continue
        # Drop pure short menu crumbs like "- Causes and Risk Factors"
        if s.startswith("- ") and len(s) < 42 and not s.endswith("."):
            continue
        # Drop repeated nav headings (short headings without terminal punctuation)
        if len(s) < 55 and not s.endswith((".", "?", ":")) and s in seen_short:
            continue
        if len(s) < 55 and not s.endswith((".", "?", ":")):
            seen_short.add(s)
        clean_lines.append(s)
    return "\n".join(clean_lines).strip()


def _clean_pmc_section_text(sec_el: ET.Element) -> str:
    """Extract clean readable paragraphs from a PMC XML section, excluding tables/refs/figs."""
    parts: list[str] = []
    title_el = sec_el.find("title")
    seen_titles: set[str] = set()
    if title_el is not None:
        t = " ".join("".join(title_el.itertext()).split()).rstrip(":")
        if t:
            parts.append(t)
            seen_titles.add(t.lower())

    def walk(node: ET.Element) -> None:
        tag = node.tag.split("}")[-1].lower()
        if tag in ("table-wrap", "table", "ref-list", "fn-group", "ack", "glossary", "fig", "fig-group"):
            return
        if tag == "p":
            txt = " ".join("".join(node.itertext()).split())
            txt = re.sub(r"\s*\[\s*\d+(?:[\s,\u2013-]+\d+)*\s*\]", "", txt)
            txt = re.sub(r"\s*\(\s*\d+(?:[\s,\u2013-]+\d+)*\s*\)", "", txt)
            txt = re.sub(r"\s+", " ", txt).strip()
            if txt and txt.lower().rstrip(":") not in seen_titles:
                parts.append(txt)
            return
        if tag == "sec":
            sub_t = node.find("title")
            if sub_t is not None:
                st = " ".join("".join(sub_t.itertext()).split()).rstrip(":")
                if st and st.lower() not in seen_titles:
                    parts.append(st)
                    seen_titles.add(st.lower())
        for child in list(node):
            if child is title_el:
                continue
            walk(child)

    walk(sec_el)
    return "\n\n".join(parts).strip()


def fetch_pmc_ccby_article(session: requests.Session, spec: dict[str, Any], now_iso: str) -> tuple[str, dict[str, str]]:
    """Fetch PMC XML, strictly validate CC BY license, extract clean sections & provenance."""
    resp = session.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        params={"db": "pmc", "id": spec["pmcid"], "retmode": "xml"},
        timeout=30,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    art = root.find(".//article")
    if art is None:
        raise RuntimeError(f"PMC{spec['pmcid']} returned no <article> XML element.")

    lic_el = art.find(".//permissions/license")
    if lic_el is None:
        raise ValueError(f"PMC{spec['pmcid']} has no <permissions/license> tag.")
    lic_href = " ".join(v for el in lic_el.iter() for k, v in el.attrib.items() if k.endswith("href"))
    lic_text = " ".join("".join(lic_el.itertext()).split())
    cc_label = verify_pure_cc_by(lic_href, lic_text)

    title = " ".join("".join(art.find(".//article-title").itertext()).split())
    journal = " ".join("".join(art.find(".//journal-title").itertext()).split()) if art.find(".//journal-title") is not None else "PubMed Central Open Access"
    pub_year = art.findtext(".//article-meta/pub-date/year", default="")
    authors: list[str] = []
    for contrib in art.findall(".//article-meta/contrib-group/contrib[@contrib-type='author']"):
        sn = (contrib.findtext(".//surname") or "").strip()
        gn = (contrib.findtext(".//given-names") or "").strip()
        if sn:
            authors.append(f"{sn} {gn}".strip())
    author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")

    extracted_blocks: list[str] = []
    abst_el = art.find(".//abstract")
    if abst_el is not None:
        abst_txt = " ".join("".join(abst_el.itertext()).split())
        abst_txt = re.sub(r"\s*\[\s*\d+(?:[\s,\u2013-]+\d+)*\s*\]", "", abst_txt)
        if abst_txt:
            extracted_blocks.append("Abstract\n" + abst_txt)

    want_keys = tuple(k.lower() for k in spec["include_sections"])
    for sec in art.findall(".//body/sec"):
        sec_title = " ".join("".join(sec.find("title").itertext()).split()) if sec.find("title") is not None else ""
        if any(k in sec_title.lower() for k in want_keys):
            sec_txt = _clean_pmc_section_text(sec)
            if sec_txt:
                extracted_blocks.append(sec_txt)

    if len(extracted_blocks) < 2:
        raise RuntimeError(f"PMC{spec['pmcid']} extracted too few sections ({len(extracted_blocks)})")

    license_url = "https://creativecommons.org/licenses/by/4.0/" if "4.0" in cc_label else "https://creativecommons.org/licenses/by/2.0/"
    header = [
        f"Source title: {title}",
        f"Source URL: {spec['canonical_url']}",
        f"Publisher: {journal} (via PubMed Central Open Access Subset, PMC{spec['pmcid']})",
        f"Authors: {author_str} ({pub_year})",
        f"License: {cc_label} ({license_url}) — Attribution required; adapted as plain-text clinical/radiologic educational excerpts (tables/references omitted).",
        f"Disease tags: {', '.join(c for c, _ in spec['disease_classes'])}",
        f"Accessed: {now_iso}",
        "",
    ]
    full_text = "\n".join(header) + "\n\n".join(extracted_blocks) + "\n"
    meta = {
        "title": title,
        "publisher": f"{journal} (PMC{spec['pmcid']})",
        "pub_date": pub_year,
        "cc_label": cc_label,
        "license_url": license_url,
        "author_str": author_str,
    }
    return full_text, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-docs-dir", type=Path, default=RAW_DOCS_DIR)
    parser.add_argument("--registry-csv", type=Path, default=REGISTRY_CSV)
    args = parser.parse_args()

    if not args.registry_csv.is_file():
        raise FileNotFoundError(f"Baseline source_registry.csv not found at {args.registry_csv}")

    # Load baseline rows excluding prior expansion runs (idempotent refresh of expansion sources)
    with args.registry_csv.open("r", encoding="utf-8", newline="") as handle:
        existing_rows = list(csv.DictReader(handle))

    baseline_rows: list[dict[str, str]] = []
    direct_baseline_classes = {"Atelectasis", "Effusion", "Emphysema", "Fibrosis", "Hernia", "Pneumonia", "Pneumothorax"}
    for row in existing_rows:
        sid = row.get("source_id", "")
        if sid.startswith(("LEGACY-", "PROJ-EDU-")) or (sid.startswith("NLM-HT-") and int(sid.split("-")[-1]) <= 16):
            row_copy = dict(row)
            cls = row_copy.get("disease_class", "")
            if sid.startswith("LEGACY-"):
                row_copy["coverage_role"] = "restricted_legacy"
            elif cls == "No Finding":
                row_copy["coverage_role"] = "non_disease_explanation"
            elif cls in direct_baseline_classes and "related" not in row_copy.get("verification_notes", "").lower():
                row_copy["coverage_role"] = "direct"
            else:
                row_copy["coverage_role"] = "related"
            baseline_rows.append(row_copy)

    session = requests.Session()
    retry_cfg = Retry(
        total=4,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_cfg)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "MedAgent-Academic-Research/1.0 (https://github.com/navaddip/MED-AGENT)"})
    now_iso = datetime.now(timezone.utc).isoformat()
    today = now_iso[:10]
    new_rows: list[dict[str, str]] = []

    # 1. Fetch extra NLM MedlinePlus Health Topics (XML)
    for spec in EXTRA_NLM_SPECS:
        data = fetch_topic_xml(session, spec["search_term"], spec["expected_url"])
        alt = ", ".join(data["alt_titles"])
        mesh = ", ".join(data["mesh"])
        lines = [
            f"Source title: {data['title']} (MedlinePlus Health Topic)",
            f"Source URL: {data['url']}",
            f"Publisher: {data['organization']}",
            "License: U.S. Federal Government Public Domain (17 U.S.C. 105) — Attribution: MedlinePlus, National Library of Medicine",
            f"Disease tags: {', '.join(c for c, _ in spec['disease_classes'])}",
            f"Retrieved via: {NLM_ENDPOINT}?db=healthTopics",
            f"Accessed: {now_iso}",
            "",
            data["title"],
        ]
        if alt:
            lines.append(f"Alternative names / synonyms: {alt}")
        if mesh:
            lines.append(f"MeSH terms: {mesh}")
        lines.extend(["", data["summary"]])
        (args.raw_docs_dir / spec["filename"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
        for cls_name, role in spec["disease_classes"]:
            new_rows.append({
                "source_id": spec["source_id"],
                "disease_class": cls_name,
                "local_filename": spec["filename"],
                "source_title": f"{data['title']} (MedlinePlus Health Topic)",
                "publisher": data["organization"],
                "source_url": data["url"],
                "publication_date": "",
                "access_date": today,
                "content_type": "nlm_health_topic_xml",
                "permission_status": "public_domain_us_gov_nlm_with_attribution",
                "attribution_requirements": "Credit MedlinePlus, National Library of Medicine; do not imply NLM/NIH endorsement.",
                "verified_by": "automated_nlm_api_check",
                "verification_notes": spec["verification_notes"],
                "coverage_role": role,
            })
        time.sleep(0.2)

    # 2. Fetch NHLBI & NCI Federal Gov Public Domain Health Information
    for spec in GOV_HTML_SPECS:
        sections: list[str] = []
        for u in spec["urls"]:
            r = session.get(u, timeout=20)
            r.raise_for_status()
            cleaned = _extract_gov_main_text(r.text)
            if cleaned:
                sections.append(f"[Section Source: {u}]\n{cleaned}")
            time.sleep(0.2)
        if not sections:
            raise RuntimeError(f"Empty extracted content for {spec['source_id']}")
        header = [
            f"Source title: {spec['title']}",
            f"Source URL: {spec['canonical_url']}",
            f"Publisher: {spec['publisher']}",
            f"License: U.S. Federal Government Public Domain — {spec['attribution']}",
            f"Disease tags: {', '.join(c for c, _ in spec['disease_classes'])}",
            f"Accessed: {now_iso}",
            "",
        ]
        (args.raw_docs_dir / spec["filename"]).write_text("\n".join(header) + "\n\n".join(sections) + "\n", encoding="utf-8")
        for cls_name, role in spec["disease_classes"]:
            new_rows.append({
                "source_id": spec["source_id"],
                "disease_class": cls_name,
                "local_filename": spec["filename"],
                "source_title": spec["title"],
                "publisher": spec["publisher"],
                "source_url": spec["canonical_url"],
                "publication_date": "",
                "access_date": today,
                "content_type": "us_gov_nih_educational_html",
                "permission_status": spec["permission_status"],
                "attribution_requirements": spec["attribution"],
                "verified_by": "automated_gov_policy_and_http_check",
                "verification_notes": spec["verification_notes"],
                "coverage_role": role,
            })

    # 3. Fetch verified pure CC BY PMC articles
    for spec in PMC_CCBY_SPECS:
        full_text, meta = fetch_pmc_ccby_article(session, spec, now_iso)
        (args.raw_docs_dir / spec["filename"]).write_text(full_text, encoding="utf-8")
        cc_slug = meta["cc_label"].lower().replace(" ", "_").replace(".", "_")
        for cls_name, role in spec["disease_classes"]:
            new_rows.append({
                "source_id": spec["source_id"],
                "disease_class": cls_name,
                "local_filename": spec["filename"],
                "source_title": meta["title"],
                "publisher": meta["publisher"],
                "source_url": spec["canonical_url"],
                "publication_date": meta["pub_date"],
                "access_date": today,
                "content_type": "pmc_open_access_cc_by_excerpt",
                "permission_status": f"{cc_slug}_open_access_with_attribution",
                "attribution_requirements": f"Credit {meta['author_str']} ({meta['pub_date']}), {meta['publisher']}, under {meta['cc_label']} ({meta['license_url']}); plain-text excerpt without tables/references.",
                "verified_by": "automated_pmc_xml_license_check",
                "verification_notes": spec["verification_notes"],
                "coverage_role": role,
            })
        time.sleep(0.6)

    all_rows = baseline_rows + new_rows
    with args.registry_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EXPANDED_REGISTRY_COLUMNS))
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k, "") for k in EXPANDED_REGISTRY_COLUMNS})

    print(
        f"Expansion complete: {len(EXTRA_NLM_SPECS) + len(GOV_HTML_SPECS) + len(PMC_CCBY_SPECS)} new curated docs written; "
        f"source_registry.csv now has {len(all_rows)} rows ({len(baseline_rows)} baseline + {len(new_rows)} new)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
