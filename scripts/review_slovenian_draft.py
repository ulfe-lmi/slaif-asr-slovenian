"""Measure draft diversity and prepare a local, unapproved review sheet."""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path
from statistics import median

from slaif_asr.config import REPO_ROOT
from slaif_asr.corpus_v2_generation import write_review_outputs
from slaif_asr.data_quality import (
    atomic_write_json, load_json, load_jsonl, sha256_file, surface_form,
)


def summarize(rows: list[dict]) -> dict:
    tokens = [surface_form(row["spoken_text"]).split() for row in rows]
    if not tokens or not all(tokens):
        raise ValueError("Empty draft or normalized sentence")
    words = Counter(token for line in tokens for token in line)
    lengths = [len(line) for line in tokens]
    openings = Counter(tuple(line[:2]) for line in tokens)
    return {
        "rows": len(rows),
        "word_tokens": sum(lengths),
        "distinct_word_forms": len(words),
        "single_occurrence_forms": sum(n == 1 for n in words.values()),
        "distinct_bigrams": len({pair for line in tokens for pair in zip(line, line[1:])}),
        "distinct_two_word_openings": len(openings),
        "max_opening_count": max(openings.values()),
        "length_words": {"min": min(lengths), "median": median(lengths), "max": max(lengths)},
        "rows_with_letter": {c: sum(c in "".join(line) for line in tokens) for c in "čšž"},
    }


def prepare(folder: Path) -> None:
    report = load_json(folder / "validation.json")
    manifest = folder / "candidates.local.jsonl"
    digest = sha256_file(manifest)
    if (report["input_partition_byte_hashes"] != {"synthetic_candidate": digest}
            or report["final_text_status"] != "DRAFT"
            or report["checks"]["protected_indexes"] != "PASSED"):
        raise ValueError("Expected the identical, protected-index checked draft")
    rows = load_jsonl(manifest)
    summary = summarize(rows)
    review = folder / "review"
    review.mkdir(mode=0o700, exist_ok=False)
    write_review_outputs(rows, {"run_directory": str(review.resolve())})
    atomic_write_json(review / "diversity.json", {"manifest_sha256": digest, **summary})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true")
    name = "sl-mistral-expanded-v1" if parser.parse_args().expanded else "sl-mistral-draft-v2"
    prepare(REPO_ROOT / "runs" / name)
