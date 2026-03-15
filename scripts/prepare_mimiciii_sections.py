"""
MIMIC-III Data Processing with Section Extraction

Generates feather files with section-parsed discharge summaries + ICD-9 codes.
Outputs two versions: top-50 codes and full (codes appearing >= 10 times).

Adapted from user's MIMIC-IV processing script (convert_mimic4_to_plm.py).
Uses CAML standard splits from explainable-medical-coding.

Usage:
    python prepare_mimiciii_sections.py
"""

import gzip
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# =============================================================================
# PATHS
# =============================================================================

RAW_DIR = Path("/data/explainable-medical-coding/data/raw/physionet.org/files/mimiciii/1.4")
SPLITS_DIR = Path("/data/explainable-medical-coding/data/splits")
OUTPUT_DIR = Path("/data/hdt/data")

# =============================================================================
# ICD-9 CODE FORMATTING (from explainable-medical-coding)
# =============================================================================

def reformat_icd9cm_code(code: str) -> str:
    """Add punctuation to ICD-9-CM code. E.g. '0019' -> '001.9'"""
    if pd.isna(code) or not code:
        return code
    if "." in code:
        return code
    if code.startswith("E"):
        if len(code) > 4:
            return code[:4] + "." + code[4:]
    elif len(code) > 3:
        return code[:3] + "." + code[3:]
    return code


def reformat_icd9pcs_code(code: str) -> str:
    """Add punctuation to ICD-9-PCS code. E.g. '0019' -> '00.19'"""
    if pd.isna(code) or not code:
        return code
    if "." in code:
        return code
    if len(code) > 2:
        return code[:2] + "." + code[2:]
    return code


# =============================================================================
# SECTION EXTRACTION (from user's MIMIC-IV script)
# =============================================================================

SECTION_WHITELIST = {
    # Discharge Diagnosis
    "discharge diagnosis", "discharge diagnoses", "final diagnosis",
    "final diagnoses", "diagnosis on discharge",
    # History of Present Illness
    "history of present illness", "hpi", "history of the present illness",
    "present illness",
    # Major Surgical or Invasive Procedure
    "major surgical or invasive procedure", "major surgical or invasive procedures",
    "major procedure", "major procedures", "surgical procedure", "surgical procedures",
    # Brief Hospital Course
    "brief hospital course", "hospital course", "clinical course",
    # Pertinent Results
    "pertinent results", "relevant results", "key results", "significant results",
    # Chief Complaint
    "chief complaint", "cc", "chief complaints",
    # Past Medical History
    "past medical history", "pmh", "medical history", "past history",
    # Discharge Medications
    "discharge medications", "medications on discharge", "discharge meds",
    # Physical Exam
    "physical exam", "physical examination",
}

SECTION_MAPPING = {
    "discharge diagnosis": "Discharge Diagnosis",
    "discharge diagnoses": "Discharge Diagnosis",
    "final diagnosis": "Discharge Diagnosis",
    "final diagnoses": "Discharge Diagnosis",
    "diagnosis on discharge": "Discharge Diagnosis",
    "history of present illness": "History of Present Illness",
    "hpi": "History of Present Illness",
    "history of the present illness": "History of Present Illness",
    "present illness": "History of Present Illness",
    "major surgical or invasive procedure": "Major Surgical or Invasive Procedure",
    "major surgical or invasive procedures": "Major Surgical or Invasive Procedure",
    "major procedure": "Major Surgical or Invasive Procedure",
    "major procedures": "Major Surgical or Invasive Procedure",
    "surgical procedure": "Major Surgical or Invasive Procedure",
    "surgical procedures": "Major Surgical or Invasive Procedure",
    "brief hospital course": "Brief Hospital Course",
    "hospital course": "Brief Hospital Course",
    "clinical course": "Brief Hospital Course",
    "pertinent results": "Pertinent Results",
    "relevant results": "Pertinent Results",
    "key results": "Pertinent Results",
    "significant results": "Pertinent Results",
    "chief complaint": "Chief Complaint",
    "cc": "Chief Complaint",
    "chief complaints": "Chief Complaint",
    "past medical history": "Past Medical History",
    "pmh": "Past Medical History",
    "medical history": "Past Medical History",
    "past history": "Past Medical History",
    "discharge medications": "Discharge Medications",
    "medications on discharge": "Discharge Medications",
    "discharge meds": "Discharge Medications",
    "physical exam": "Physical Exam",
    "physical examination": "Physical Exam",
}

RECOMMENDED_SECTIONS = [
    "Discharge Diagnosis",
    "History of Present Illness",
    "Major Surgical or Invasive Procedure",
    "Brief Hospital Course",
    "Pertinent Results",
    "Chief Complaint",
    "Past Medical History",
    "Discharge Medications",
    "Physical Exam",
]


def extract_sections_whitelist(text: str) -> dict:
    """Extract sections using whitelist approach (from user's MIMIC-IV script)."""
    sections = {}
    if pd.isna(text):
        return sections

    lines = text.split("\n")
    current_section = None
    current_content = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_section:
                current_content.append(line)
            continue

        cleaned = " ".join(stripped.split())

        if ":" in cleaned:
            colon_idx = cleaned.index(":")
            potential_header = cleaned[:colon_idx].strip()
            content_after_colon = cleaned[colon_idx + 1 :].strip()

            header_lower = potential_header.lower()
            if header_lower in SECTION_WHITELIST:
                if current_section:
                    sections[current_section] = "\n".join(current_content).strip()

                current_section = SECTION_MAPPING.get(header_lower, potential_header)
                current_content = []

                if content_after_colon:
                    current_content.append(content_after_colon)
                continue

        if current_section:
            current_content.append(line)

    if current_section:
        sections[current_section] = "\n".join(current_content).strip()

    return sections


def extract_recommended_sections(text: str) -> dict:
    """Extract only the recommended sections with standardized names."""
    all_sections = extract_sections_whitelist(text)
    return {name: all_sections.get(name, "") for name in RECOMMENDED_SECTIONS}


# =============================================================================
# DATA LOADING
# =============================================================================

def load_raw_data():
    """Load and merge NOTEEVENTS + DIAGNOSES_ICD + PROCEDURES_ICD."""
    logger.info("Loading NOTEEVENTS...")
    notes = pd.read_csv(RAW_DIR / "NOTEEVENTS.csv.gz")
    notes = notes[notes["CATEGORY"] == "Discharge summary"].copy()
    notes = notes.dropna(subset=["TEXT"])
    logger.info(f"  {len(notes)} discharge summaries")

    # Join multiple notes for same HADM_ID (discharge + addendum)
    notes = notes.sort_values(
        ["HADM_ID", "DESCRIPTION", "CHARTTIME", "CHARTDATE", "ROW_ID"],
        ascending=[True, False, True, True, True],
    )
    notes = notes.groupby(["SUBJECT_ID", "HADM_ID"]).agg({"TEXT": " ".join}).reset_index()
    notes = notes.rename(columns={"HADM_ID": "_id", "SUBJECT_ID": "subject_id", "TEXT": "text"})
    logger.info(f"  {len(notes)} unique admissions after joining addendums")

    logger.info("Loading DIAGNOSES_ICD...")
    diag = pd.read_csv(RAW_DIR / "DIAGNOSES_ICD.csv.gz", dtype={"ICD9_CODE": str})
    diag = diag.dropna(subset=["ICD9_CODE"])
    diag["ICD9_CODE"] = diag["ICD9_CODE"].apply(reformat_icd9cm_code)
    diag = diag.drop_duplicates(subset=["HADM_ID", "ICD9_CODE"])
    diag_grouped = diag.groupby("HADM_ID").agg({"ICD9_CODE": list}).reset_index()
    diag_grouped = diag_grouped.rename(columns={"HADM_ID": "_id", "ICD9_CODE": "diagnosis_codes"})
    logger.info(f"  {len(diag_grouped)} admissions with diagnosis codes")

    logger.info("Loading PROCEDURES_ICD...")
    proc = pd.read_csv(RAW_DIR / "PROCEDURES_ICD.csv.gz", dtype={"ICD9_CODE": str})
    proc = proc.dropna(subset=["ICD9_CODE"])
    proc["ICD9_CODE"] = proc["ICD9_CODE"].apply(reformat_icd9pcs_code)
    proc = proc.drop_duplicates(subset=["HADM_ID", "ICD9_CODE"])
    proc_grouped = proc.groupby("HADM_ID").agg({"ICD9_CODE": list}).reset_index()
    proc_grouped = proc_grouped.rename(columns={"HADM_ID": "_id", "ICD9_CODE": "procedure_codes"})
    logger.info(f"  {len(proc_grouped)} admissions with procedure codes")

    # Merge
    df = notes.merge(diag_grouped, on="_id", how="inner")
    df = df.merge(proc_grouped, on="_id", how="left")
    df["procedure_codes"] = df["procedure_codes"].apply(lambda x: x if isinstance(x, list) else [])
    df["diagnosis_codes"] = df["diagnosis_codes"].apply(lambda x: x if isinstance(x, list) else [])
    logger.info(f"  {len(df)} admissions after merge (inner join on diagnosis codes)")

    return df


def keep_top_k_codes(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep only top-k most frequent codes across diagnosis + procedure."""
    all_codes = []
    for _, row in df.iterrows():
        all_codes.extend(row["diagnosis_codes"])
        all_codes.extend(row["procedure_codes"])
    code_counts = Counter(all_codes)
    top_codes = set(c for c, _ in code_counts.most_common(k))

    df["diagnosis_codes"] = df["diagnosis_codes"].apply(lambda cs: [c for c in cs if c in top_codes])
    df["procedure_codes"] = df["procedure_codes"].apply(lambda cs: [c for c in cs if c in top_codes])
    return df


def filter_rare_codes(df: pd.DataFrame, min_count: int = 10) -> pd.DataFrame:
    """Remove codes appearing fewer than min_count times."""
    all_codes = []
    for _, row in df.iterrows():
        all_codes.extend(row["diagnosis_codes"])
        all_codes.extend(row["procedure_codes"])
    code_counts = Counter(all_codes)
    codes_to_keep = set(c for c, cnt in code_counts.items() if cnt >= min_count)

    n_before = len(code_counts)
    df["diagnosis_codes"] = df["diagnosis_codes"].apply(lambda cs: [c for c in cs if c in codes_to_keep])
    df["procedure_codes"] = df["procedure_codes"].apply(lambda cs: [c for c in cs if c in codes_to_keep])
    logger.info(f"  Code filtering (min_count={min_count}): {n_before} -> {len(codes_to_keep)} codes")
    return df


# =============================================================================
# MAIN
# =============================================================================

def process_and_save(df: pd.DataFrame, splits_path: Path, output_path: Path, variant: str):
    """Add sections, splits, and save as feather."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing variant: {variant}")
    logger.info(f"{'='*60}")

    # Load CAML splits
    splits = pd.read_feather(splits_path)
    df_split = df.merge(splits, on="_id", how="inner")
    logger.info(f"  After split join: {len(df_split)} samples")
    logger.info(f"  Split distribution: {df_split['split'].value_counts().to_dict()}")

    # Create target column (diagnosis + procedure)
    df_split["target"] = df_split.apply(
        lambda row: row["diagnosis_codes"] + row["procedure_codes"], axis=1
    )
    df_split["num_targets"] = df_split["target"].apply(len)

    # Remove samples with no codes
    before = len(df_split)
    df_split = df_split[df_split["num_targets"] > 0].copy()
    if len(df_split) < before:
        logger.info(f"  Removed {before - len(df_split)} samples with no codes")

    # Extract sections
    logger.info(f"  Extracting sections from {len(df_split)} documents...")
    sections_list = []
    for _, row in tqdm(df_split.iterrows(), total=len(df_split), desc="Extracting sections"):
        sections = extract_recommended_sections(row["text"])
        sections_list.append(sections)

    df_split["sections_json"] = [json.dumps(s) for s in sections_list]
    df_split["sections_available"] = [
        [name for name, content in s.items() if content.strip()] for s in sections_list
    ]
    df_split["num_sections"] = df_split["sections_available"].apply(len)

    # Add individual section columns
    for section_name in RECOMMENDED_SECTIONS:
        safe_name = section_name.replace(" ", "_").replace("/", "_").lower()
        df_split[f"section_{safe_name}"] = [s.get(section_name, "") for s in sections_list]

    # Statistics
    logger.info(f"\n  Dataset statistics ({variant}):")
    logger.info(f"    Total documents: {len(df_split)}")
    logger.info(f"    Avg sections per doc: {df_split['num_sections'].mean():.1f}")
    logger.info(f"    Docs with 0 sections: {(df_split['num_sections'] == 0).sum()}")
    logger.info(f"    Docs with all 9 sections: {(df_split['num_sections'] == 9).sum()}")
    logger.info(f"    Avg codes per doc: {df_split['num_targets'].mean():.1f}")

    # Unique codes
    all_codes = set()
    for codes in df_split["target"]:
        all_codes.update(codes)
    logger.info(f"    Unique codes: {len(all_codes)}")

    # Section coverage
    logger.info(f"\n  Section coverage ({variant}):")
    for section_name in RECOMMENDED_SECTIONS:
        safe_name = section_name.replace(" ", "_").replace("/", "_").lower()
        col_name = f"section_{safe_name}"
        non_empty = (df_split[col_name].str.strip() != "").sum()
        coverage = non_empty / len(df_split) * 100
        logger.info(f"    {section_name:45s} {coverage:5.1f}% ({non_empty} docs)")

    # Select columns for output
    output_cols = [
        "_id", "subject_id", "text", "diagnosis_codes", "procedure_codes",
        "target", "num_targets", "split",
        "sections_json", "sections_available", "num_sections",
    ]
    for section_name in RECOMMENDED_SECTIONS:
        safe_name = section_name.replace(" ", "_").replace("/", "_").lower()
        output_cols.append(f"section_{safe_name}")

    df_out = df_split[output_cols].reset_index(drop=True)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_feather(output_path)
    file_size = output_path.stat().st_size / 1024**2
    logger.info(f"\n  Saved to: {output_path} ({file_size:.1f} MB)")

    return df_out


def main():
    logger.info("=" * 60)
    logger.info("MIMIC-III ICD-9 Data Processing with Section Extraction")
    logger.info("=" * 60)

    # Step 1: Load raw data
    df = load_raw_data()

    # Step 2: Top-50 version
    df_50 = df.copy()
    df_50 = keep_top_k_codes(df_50, k=50)
    process_and_save(
        df_50,
        splits_path=SPLITS_DIR / "mimiciii_50_splits.feather",
        output_path=OUTPUT_DIR / "mimiciii_icd9_50_with_sections.feather",
        variant="top-50",
    )

    # Step 3: Full version (codes appearing >= 10 times)
    df_full = df.copy()
    df_full = filter_rare_codes(df_full, min_count=10)
    process_and_save(
        df_full,
        splits_path=SPLITS_DIR / "mimiciii_full_splits.feather",
        output_path=OUTPUT_DIR / "mimiciii_icd9_full_with_sections.feather",
        variant="full",
    )

    logger.info("\n" + "=" * 60)
    logger.info("ALL PROCESSING COMPLETE!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
