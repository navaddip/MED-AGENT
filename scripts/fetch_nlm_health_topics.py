"""Fetch public-domain MedlinePlus Health Topics via NLM XML web service.

Queries https://wsearch.nlm.nih.gov/ws/query?db=healthTopics (no restricted
HTML scraping and no A.D.A.M. Medical Encyclopedia pages) and writes clean,
attributed text documents plus `knowledge_base/source_registry.csv`.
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DOCS_DIR = PROJECT_ROOT / "knowledge_base" / "raw_docs"
REGISTRY_CSV = PROJECT_ROOT / "knowledge_base" / "source_registry.csv"

NLM_ENDPOINT = "https://wsearch.nlm.nih.gov/ws/query"

# Curated canonical MedlinePlus Health Topic targets mapped to the 15 NIH ChestX-ray14 classes.
# None use `/ency/` (A.D.A.M. copyrighted encyclopedia); all are NLM federal public domain.
TOPIC_SPECS: list[dict[str, Any]] = [
    {
        "source_id": "NLM-HT-01",
        "filename": "collapsed_lung_nlm_topic.txt",
        "search_term": "collapsed lung",
        "expected_url": "https://medlineplus.gov/collapsedlung.html",
        "disease_classes": ["Atelectasis", "Pneumothorax"],
        "verification_notes": "Covers partial/complete lung collapse (atelectasis & pneumothorax).",
    },
    {
        "source_id": "NLM-HT-02",
        "filename": "pleural_disorders_nlm_topic.txt",
        "search_term": "pleural disorders",
        "expected_url": "https://medlineplus.gov/pleuraldisorders.html",
        "disease_classes": ["Effusion", "Pneumothorax", "Pleural_Thickening"],
        "verification_notes": "Covers pleurisy, pleural effusion, and pneumothorax.",
    },
    {
        "source_id": "NLM-HT-03",
        "filename": "pneumonia_nlm_topic.txt",
        "search_term": "pneumonia",
        "expected_url": "https://medlineplus.gov/pneumonia.html",
        "disease_classes": ["Pneumonia", "Consolidation", "Infiltration"],
        "verification_notes": "Direct topic for Pneumonia; partial context for consolidation/infiltrates.",
    },
    {
        "source_id": "NLM-HT-04",
        "filename": "emphysema_nlm_topic.txt",
        "search_term": "emphysema",
        "expected_url": "https://medlineplus.gov/emphysema.html",
        "disease_classes": ["Emphysema"],
        "verification_notes": "Direct MedlinePlus Health Topic for Emphysema.",
    },
    {
        "source_id": "NLM-HT-05",
        "filename": "copd_nlm_topic.txt",
        "search_term": "copd",
        "expected_url": "https://medlineplus.gov/copd.html",
        "disease_classes": ["Emphysema"],
        "verification_notes": "Companion obstructive lung disease topic covering emphysema & bronchitis.",
    },
    {
        "source_id": "NLM-HT-06",
        "filename": "pulmonary_fibrosis_nlm_topic.txt",
        "search_term": "pulmonary fibrosis",
        "expected_url": "https://medlineplus.gov/pulmonaryfibrosis.html",
        "disease_classes": ["Fibrosis"],
        "verification_notes": "Direct MedlinePlus Health Topic for Pulmonary Fibrosis.",
    },
    {
        "source_id": "NLM-HT-07",
        "filename": "interstitial_lung_diseases_nlm_topic.txt",
        "search_term": "interstitial lung diseases",
        "expected_url": "https://medlineplus.gov/interstitiallungdiseases.html",
        "disease_classes": ["Fibrosis", "Infiltration"],
        "verification_notes": "Covers diffuse parenchymal lung scarring and interstitial patterns.",
    },
    {
        "source_id": "NLM-HT-08",
        "filename": "edema_nlm_topic.txt",
        "search_term": "edema",
        "expected_url": "https://medlineplus.gov/edema.html",
        "disease_classes": ["Edema"],
        "verification_notes": "General edema topic including fluid accumulation context.",
    },
    {
        "source_id": "NLM-HT-09",
        "filename": "heart_failure_nlm_topic.txt",
        "search_term": "heart failure",
        "expected_url": "https://medlineplus.gov/heartfailure.html",
        "disease_classes": ["Cardiomegaly", "Edema", "Effusion"],
        "verification_notes": "Related clinical topic linking cardiomegaly/heart pumping dysfunction and pulmonary fluid.",
    },
    {
        "source_id": "NLM-HT-10",
        "filename": "cardiomyopathy_nlm_topic.txt",
        "search_term": "cardiomyopathy",
        "expected_url": "https://medlineplus.gov/cardiomyopathy.html",
        "disease_classes": ["Cardiomegaly"],
        "verification_notes": "Related structural heart muscle enlargement/thickening topic (partial proxy for Cardiomegaly).",
    },
    {
        "source_id": "NLM-HT-11",
        "filename": "hiatal_hernia_nlm_topic.txt",
        "search_term": "hiatal hernia",
        "expected_url": "https://medlineplus.gov/hiatalhernia.html",
        "disease_classes": ["Hernia"],
        "verification_notes": "Covers diaphragmatic hiatal protrusion relevant to NIH CXR Hernia label.",
    },
    {
        "source_id": "NLM-HT-12",
        "filename": "lung_cancer_nlm_topic.txt",
        "search_term": "lung cancer",
        "expected_url": "https://medlineplus.gov/lungcancer.html",
        "disease_classes": ["Mass", "Nodule"],
        "verification_notes": "Covers malignant lung masses/nodules and screening context (partial proxy).",
    },
    {
        "source_id": "NLM-HT-13",
        "filename": "lung_diseases_nlm_topic.txt",
        "search_term": "lung diseases",
        "expected_url": "https://medlineplus.gov/lungdiseases.html",
        "disease_classes": ["Consolidation", "Infiltration", "Mass", "Nodule"],
        "verification_notes": "Broad pulmonary disease taxonomy & diagnostic context.",
    },
    {
        "source_id": "NLM-HT-14",
        "filename": "asbestos_and_mesothelioma_nlm_topic.txt",
        "search_term": "mesothelioma",
        "expected_url": "https://medlineplus.gov/mesothelioma.html",
        "disease_classes": ["Pleural_Thickening"],
        "verification_notes": "Covers asbestos-related pleural lining disease (partial proxy for Pleural_Thickening).",
    },
    {
        "source_id": "NLM-HT-15",
        "filename": "xrays_and_imaging_nlm_topic.txt",
        "search_term": "x-rays",
        "expected_url": "https://medlineplus.gov/xrays.html",
        "disease_classes": ["No Finding", "Consolidation", "Infiltration"],
        "verification_notes": "Public-domain NLM topic explaining chest radiography basics and diagnostic limits.",
    },
    {
        "source_id": "NLM-HT-16",
        "filename": "heart_health_tests_nlm_topic.txt",
        "search_term": "heart health tests",
        "expected_url": "https://medlineplus.gov/hearthealthtests.html",
        "disease_classes": ["Cardiomegaly"],
        "verification_notes": "Explains cardiac imaging including chest x-ray assessment of heart size/shape.",
    },
]

LEGACY_SPECS: list[dict[str, str]] = [
    {
        "source_id": "LEGACY-ENCY-01",
        "disease_class": "Atelectasis",
        "local_filename": "atelectasis_medlineplus.txt",
        "source_title": "Atelectasis: MedlinePlus Medical Encyclopedia",
        "publisher": "A.D.A.M., Inc. (hosted on MedlinePlus)",
        "source_url": "https://medlineplus.gov/ency/article/000065.htm",
        "publication_date": "2024-08-19",
        "access_date": "2026-10-19",
        "content_type": "third_party_medical_encyclopedia",
        "permission_status": "restricted_third_party_adam_do_not_redistribute",
        "attribution_requirements": "Copyrighted by A.D.A.M., Inc. / Ebix; no redistribution or commercial reuse without written consent.",
        "verified_by": "automated_license_audit",
        "verification_notes": "Pre-existing starter file retained locally for reproducibility only; replaced for open redistribution by NLM Health Topics.",
    },
    {
        "source_id": "LEGACY-ENCY-02",
        "disease_class": "Effusion",
        "local_filename": "pleural_effusion_medlineplus.txt",
        "source_title": "Pleural effusion: MedlinePlus Medical Encyclopedia",
        "publisher": "A.D.A.M., Inc. (hosted on MedlinePlus)",
        "source_title_alt": "",
        "source_url": "https://medlineplus.gov/ency/article/000086.htm",
        "publication_date": "2024-08-19",
        "access_date": "2026-10-19",
        "content_type": "third_party_medical_encyclopedia",
        "permission_status": "restricted_third_party_adam_do_not_redistribute",
        "attribution_requirements": "Copyrighted by A.D.A.M., Inc. / Ebix; no redistribution or commercial reuse without written consent.",
        "verified_by": "automated_license_audit",
        "verification_notes": "Pre-existing starter file retained locally for reproducibility only; replaced for open redistribution by NLM Health Topics.",
    },
]

REGISTRY_COLUMNS = (
    "source_id",
    "disease_class",
    "local_filename",
    "source_title",
    "publisher",
    "source_url",
    "publication_date",
    "access_date",
    "content_type",
    "permission_status",
    "attribution_requirements",
    "verified_by",
    "verification_notes",
)

_TAG_RE = re.compile(r"<[^>]+>")


def strip_html_clean(raw: str) -> str:
    """Convert embedded HTML markup inside MedlinePlus XML summaries into plain prose."""
    text = html.unescape(raw or "")
    text = re.sub(r"</(p|li|h\d|div|tr)>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li[^>]*>", "\n- ", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = _TAG_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank:
                cleaned_lines.append("")
            prev_blank = True
        else:
            cleaned_lines.append(line)
            prev_blank = False
    return "\n".join(cleaned_lines).strip()


def fetch_topic_xml(session: requests.Session, term: str, expected_url: str) -> dict[str, Any]:
    """Query wsearch.nlm.nih.gov and select the canonical target URL record."""
    resp = session.get(
        NLM_ENDPOINT,
        params={"db": "healthTopics", "term": term, "retmax": 10},
        timeout=25,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    for doc in root.findall(".//document"):
        url = str(doc.attrib.get("url") or "").strip()
        if url.rstrip("/") != expected_url.rstrip("/"):
            continue
        fields: dict[str, list[str]] = {}
        for content in doc.findall("content"):
            name = str(content.attrib.get("name") or "").strip()
            val = strip_html_clean("".join(content.itertext()))
            if val:
                fields.setdefault(name, []).append(val)
        return {
            "url": url,
            "title": (fields.get("title") or [""])[0],
            "organization": (fields.get("organizationName") or ["National Library of Medicine"])[0],
            "alt_titles": fields.get("altTitle") or [],
            "mesh": fields.get("mesh") or [],
            "summary": (fields.get("FullSummary") or [""])[0],
        }
    raise RuntimeError(f"Expected NLM Health Topic URL {expected_url!r} not found for term {term!r}")


def write_no_finding_note(raw_docs_dir: Path, accessed_iso: str) -> dict[str, str]:
    """Write educational guidance explaining the NIH ChestX-ray14 'No Finding' label."""
    filename = "no_finding_educational_note.txt"
    content = "\n".join(
        [
            "Source title: Interpreting 'No Finding' and Negative Screening Limits in Chest Radiography",
            "Source URL: https://medlineplus.gov/xrays.html",
            "Publisher: MedAgent Educational Documentation (referencing NLM MedlinePlus X-Rays & NIH ChestX-ray14 Dataset Documentation)",
            "Permission: MIT License (Project Educational Note); NLM X-Rays reference is U.S. Government Public Domain",
            f"Accessed: {accessed_iso}",
            "",
            "What 'No Finding' Means in NIH ChestX-ray14:",
            "In the NIH ChestX-ray14 benchmark dataset, 'No Finding' is NOT a disease diagnosis. It indicates that none of the 14 target radiographic pathology labels (Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pleural Thickening, Pneumonia, Pneumothorax) were extracted as positive findings from the retrospective clinical radiology report.",
            "",
            "Limitations of a Negative or 'No Finding' Classifier Prediction:",
            "- Automated deep learning models trained on NLP-extracted report labels can produce false negatives, especially for subtle opacities, early infections, small nodules, or suboptimal inspiratory/portable projections.",
            "- An absence of one of the 14 NIH ChestX-ray14 classes does not exclude other cardiopulmonary, mediastinal, vascular, bony, or extra-thoracic abnormalities outside the 14 label definitions.",
            "- A standard chest radiograph (chest X-ray) may not detect every pulmonary, cardiac, or structural condition; follow-up clinical examination, additional views, or chest CT may be required by a qualified physician.",
            "- MedAgent outputs uncalibrated and calibrated research scores strictly for educational study; never use a high 'No Finding' score or below-threshold abnormality scores to rule out urgent clinical disease.",
        ]
    )
    (raw_docs_dir / filename).write_text(content + "\n", encoding="utf-8")
    return {
        "source_id": "PROJ-EDU-01",
        "disease_class": "No Finding",
        "local_filename": filename,
        "source_title": "Interpreting 'No Finding' and Negative Screening Limits in Chest Radiography",
        "publisher": "MedAgent Educational Documentation (with NLM X-Rays reference)",
        "source_url": "https://medlineplus.gov/xrays.html",
        "publication_date": accessed_iso[:10],
        "access_date": accessed_iso[:10],
        "content_type": "educational_non_disease_explanation",
        "permission_status": "mit_project_note_public_domain_ref",
        "attribution_requirements": "Credit MedAgent educational note and NLM MedlinePlus X-Rays reference.",
        "verified_by": "automated_project_authoring",
        "verification_notes": "Explains non-disease label semantics and negative prediction risks.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-docs-dir", type=Path, default=RAW_DOCS_DIR)
    parser.add_argument("--registry-csv", type=Path, default=REGISTRY_CSV)
    args = parser.parse_args()

    args.raw_docs_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "MedAgent-Academic-Research/1.0 (https://github.com/navaddip/MED-AGENT)"})

    now_iso = datetime.now(timezone.utc).isoformat()
    today = now_iso[:10]
    registry_rows: list[dict[str, str]] = [dict(r) for r in LEGACY_SPECS]

    for spec in TOPIC_SPECS:
        data = fetch_topic_xml(session, spec["search_term"], spec["expected_url"])
        alt = ", ".join(data["alt_titles"])
        mesh = ", ".join(data["mesh"])
        text_lines = [
            f"Source title: {data['title']} (MedlinePlus Health Topic)",
            f"Source URL: {data['url']}",
            f"Publisher: {data['organization']}",
            "License: U.S. Federal Government Public Domain (17 U.S.C. 105) — Attribution: MedlinePlus, National Library of Medicine",
            f"Disease tags: {', '.join(spec['disease_classes'])}",
            f"Retrieved via: {NLM_ENDPOINT}?db=healthTopics",
            f"Accessed: {now_iso}",
            "",
            data["title"],
        ]
        if alt:
            text_lines.append(f"Alternative names / synonyms: {alt}")
        if mesh:
            text_lines.append(f"MeSH terms: {mesh}")
        text_lines.extend(["", data["summary"]])

        out_path = args.raw_docs_dir / spec["filename"]
        out_path.write_text("\n".join(text_lines) + "\n", encoding="utf-8")

        for cls_name in spec["disease_classes"]:
            registry_rows.append(
                {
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
                }
            )
        time.sleep(0.25)

    no_finding_row = write_no_finding_note(args.raw_docs_dir, now_iso)
    registry_rows.append(no_finding_row)

    args.registry_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.registry_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REGISTRY_COLUMNS))
        writer.writeheader()
        for row in registry_rows:
            writer.writerow({k: row.get(k, "") for k in REGISTRY_COLUMNS})

    print(f"Wrote {len(TOPIC_SPECS) + 1} new source documents and {len(registry_rows)} registry entries to {args.registry_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
