"""
MIMIC-III ICD Coding Dataset for HDT.

Loads feather files (with sections) and converts to HDT hierarchical format.
Each document becomes [[sent1, sent2, ...], [sent1, ...], ...] where the
outer list is sections and inner lists are sentences.

Usage:
    from data.mimic_icd import MimicICDDataset
    dataset = MimicICDDataset(
        feather_path="/data/hdt/data/mimiciii_icd9_50_with_sections.feather",
        split="train",
        tokenizer=hdt_tokenizer,
    )
"""

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# SciSpacy sentence splitter for biomedical text
# Handles medical abbreviations (q.d., b.i.d., s/p, etc.) better than regex
try:
    import spacy
    _nlp = spacy.load("en_core_sci_sm")
    _nlp.max_length = 200000  # allow long clinical notes
except Exception:
    _nlp = None


def split_into_sentences(text: str, max_sent_len: int = 512) -> list[str]:
    """Split text into sentences using SciSpacy (biomedical model).

    Falls back to simple regex if SciSpacy is not available.
    """
    if not text or not text.strip():
        return []

    if _nlp is not None:
        doc = _nlp(text)
        sentences = []
        for s in doc.sents:
            txt = s.text.strip()
            if len(txt) < 5:
                continue
            if len(txt) > max_sent_len:
                txt = txt[:max_sent_len]
            sentences.append(txt)
        return sentences

    # Fallback: simple regex splitting
    paragraphs = re.split(r"\n\s*\n", text)
    sentences = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", para)
        for s in sents:
            s = s.strip()
            if len(s) < 5:
                continue
            if len(s) > max_sent_len:
                s = s[:max_sent_len]
            sentences.append(s)
    return sentences


def sections_json_to_hdt_format(
    sections_json: str,
    full_text: str,
    recommended_sections: list[str],
) -> list[list[str]]:
    """Convert sections_json to HDT hierarchical format.

    Returns:
        List of sections, where each section is a list of sentences.
        Format: [[sent1, sent2, ...], [sent1, ...], ...]
    """
    sections = json.loads(sections_json)

    document = []
    used_sections = set()

    # Process recommended sections in order
    for sec_name in recommended_sections:
        content = sections.get(sec_name, "").strip()
        if not content:
            continue

        sents = split_into_sentences(content)
        if sents:
            document.append(sents)
            used_sections.add(sec_name)

    # Fallback: if no sections found, use full text as single section
    if not document:
        sents = split_into_sentences(full_text)
        if sents:
            document.append(sents)

    # Guard against empty document (HDTTokenizer crashes on empty list)
    if not document:
        document = [["[empty]"]]

    return document


RECOMMENDED_SECTIONS = [
    "Discharge Diagnosis",
    "History of Present Illness",
    "Chief Complaint",
    "Past Medical History",
    "Physical Exam",
    "Brief Hospital Course",
]


class MimicICDDataset(Dataset):
    """MIMIC-III ICD coding dataset for HDT.

    Each item returns:
        - document: list of sections, each section is a list of sentence strings
        - label: multi-hot numpy array of ICD codes
        - _id: hospital admission ID
    """

    def __init__(
        self,
        feather_path: str,
        split: str = "train",
        tokenizer=None,
        max_document_length: int = 8192,
        code_list: Optional[list[str]] = None,
    ):
        """
        Args:
            feather_path: Path to feather file with sections.
            split: One of "train", "val", "test".
            tokenizer: Optional HDTTokenizer instance. If provided, returns
                       tokenized output instead of raw text.
            max_document_length: Max tokens for HDT tokenizer.
            code_list: Ordered list of ICD codes. If None, auto-detected
                       from training data.
        """
        df = pd.read_feather(feather_path)
        needed_cols = ["_id", "text", "sections_json", "target"]
        self.df = df[df["split"] == split][needed_cols].reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_document_length = max_document_length

        # Build code vocabulary
        if code_list is not None:
            self.code_list = code_list
        else:
            # Auto-detect from all data (not just this split)
            all_codes = set()
            for codes in df["target"]:
                all_codes.update(codes)
            self.code_list = sorted(all_codes)

        self.code_to_idx = {c: i for i, c in enumerate(self.code_list)}
        self.num_labels = len(self.code_list)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Build hierarchical document
        document = sections_json_to_hdt_format(
            row["sections_json"],
            row["text"],
            RECOMMENDED_SECTIONS,
        )

        # Multi-hot label
        label = np.zeros(self.num_labels, dtype=np.float32)
        for code in row["target"]:
            if code in self.code_to_idx:
                label[self.code_to_idx[code]] = 1.0

        result = {
            "_id": row["_id"],
            "document": document,
            "label": label,
        }

        # Optionally tokenize
        if self.tokenizer is not None:
            tokenized = self.tokenizer(document)
            result.update(tokenized)

        return result

    def get_code_list(self) -> list[str]:
        """Return the ordered list of ICD codes."""
        return self.code_list


def collate_fn(batch: list[dict]) -> dict:
    """Collate function for DataLoader.

    Stacks numpy arrays into tensors. Keeps documents and _ids as lists.
    """
    result = {}
    keys = batch[0].keys()

    for key in keys:
        values = [item[key] for item in batch]

        if key in ("_id", "document"):
            result[key] = values
        elif isinstance(values[0], np.ndarray):
            result[key] = torch.from_numpy(np.stack(values))
        else:
            result[key] = values

    return result
