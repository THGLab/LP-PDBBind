#!/usr/bin/env python3
"""Remove train and val complexes that leak protein sequence similarity.

Two sources of protein sequence leakage occurred in the original LP-PDBBind
splitting pipeline:
  1. Cross-category blindness: pairwise protein sequence similarities were
     computed only within coarse-grained functional categories parsed from PDB
     HEADER records (assuming zero similarity across categories). Because the
     same protein can appear under different PDB headers, complexes with > 0.5
     identity to val/test remained in train, and cross-category complexes with
     > 0.9 identity to test remained in val.
  2. Premature val assignment during iterative expansion & multi-chain ':'
     concatenation: assigning 0.5 < sim <= 0.9 neighbors to val before test
     expansion finished left same-category val complexes with > 0.9 identity to
     later-added test complexes. In addition, concatenating non-identical chains
     with ':' in multimeric entries can depress global alignment identity even
     when two complexes share a 100% identical protein chain.

This script performs an all-vs-all cross-split check across ALL protein
categories, clearing `new_split` to NaN/empty (matching previously discarded
entries) for:
  - Any `train` complex with global Needleman-Wunsch sequence identity >
    `train_cutoff` (default 0.5, BLOSUM62, gap open -10, gap extend -0.5,
    dropping ':' separators) OR an exact monomer chain (>= `min_chain_len`,
    default 30 aa) shared with any `val` or `test` complex.
  - Any `val` complex with global Needleman-Wunsch sequence identity >
    `val_test_cutoff` (default 0.9) OR an exact monomer chain
    (>= `min_chain_len`, default 30 aa) shared with any `test` complex.

Usage:
    python dataset_creation/filter_cross_category_leakage.py \\
        --input dataset/LP_PDBBind.csv \\
        --output dataset/LP_PDBBind.csv
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from multiprocessing import Pool
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

# Standard 20 amino acids + ambiguous/non-standard bucket for exact upper-bound prefiltering
_AA_ALPHABET = "ARNDCQEGHILKMFPSTWYVBZX*"
_AA_INDEX = {aa: idx for idx, aa in enumerate(_AA_ALPHABET)}
_FALLBACK_IDX = _AA_INDEX["X"]

# Worker-process globals initialized via `_init_worker`
_W_ALIGNER: Optional[Align.PairwiseAligner] = None
_W_TARGET_SEQS: List[str] = []
_W_TARGET_PDBS: List[str] = []
_W_TARGET_SPLITS: List[str] = []
_W_TARGET_COUNTS: Optional[np.ndarray] = None
_W_TARGET_LENS: Optional[np.ndarray] = None
_W_CUTOFF: float = 0.5


def _build_aligner() -> Align.PairwiseAligner:
    aligner = Align.PairwiseAligner(
        mode="global",
        open_gap_score=-10.0,
        extend_gap_score=-0.5,
    )
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    return aligner


def _seq_to_counts(seq: str) -> np.ndarray:
    counts = np.zeros(len(_AA_ALPHABET), dtype=np.int32)
    for ch in seq:
        counts[_AA_INDEX.get(ch, _FALLBACK_IDX)] += 1
    return counts


def _global_identity(aligner: Align.PairwiseAligner, seq1: str, seq2: str) -> float:
    """Global alignment identity matching calc_similarities.ipynb."""
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 1.0
    a, b = aligner.align(seq1, seq2)[0]
    return sum(x == y for x, y in zip(a, b)) / len(a)


def _sanitize_seq(raw_seq: str) -> str:
    """Strip ':' chain separators and map any non-BLOSUM62 characters to 'X'."""
    cleaned = raw_seq.replace(":", "")
    return "".join(ch if ch in _AA_INDEX else "X" for ch in cleaned)


def _init_worker(
    target_pdbs: List[str],
    target_splits: List[str],
    target_seqs: List[str],
    target_counts: np.ndarray,
    target_lens: np.ndarray,
    cutoff: float,
) -> None:
    global _W_ALIGNER, _W_TARGET_PDBS, _W_TARGET_SPLITS, _W_TARGET_SEQS
    global _W_TARGET_COUNTS, _W_TARGET_LENS, _W_CUTOFF
    _W_ALIGNER = _build_aligner()
    _W_TARGET_PDBS = target_pdbs
    _W_TARGET_SPLITS = target_splits
    _W_TARGET_SEQS = target_seqs
    _W_TARGET_COUNTS = target_counts
    _W_TARGET_LENS = target_lens
    _W_CUTOFF = cutoff


def _check_source_chunk(
    chunk: Sequence[Tuple[str, str, np.ndarray]]
) -> List[Tuple[str, str, str, float, str]]:
    """Return violations for a chunk of unique (seq_key, seq, counts).

    Uses two mathematically exact (zero false negative) upper bounds before
    running Needleman-Wunsch alignment:
      1. Length ratio: min(L1, L2) / max(L1, L2) > cutoff
      2. AA composition: sum_a min(c1[a], c2[a]) / max(L1, L2) > cutoff
    """
    assert _W_ALIGNER is not None
    assert _W_TARGET_COUNTS is not None
    assert _W_TARGET_LENS is not None

    target_counts = _W_TARGET_COUNTS
    target_lens = _W_TARGET_LENS
    cutoff = _W_CUTOFF
    results: List[Tuple[str, str, str, float, str]] = []

    for seq_key, seq, counts in chunk:
        seq_len = len(seq)
        if seq_len == 0:
            continue

        # Exact upper bound 1: length ratio
        max_lens = np.maximum(target_lens, seq_len)
        min_lens = np.minimum(target_lens, seq_len)
        cand_idx = np.flatnonzero(min_lens > cutoff * max_lens)
        if cand_idx.size == 0:
            continue

        # Exact upper bound 2: amino-acid multiset intersection
        common = np.minimum(target_counts[cand_idx], counts).sum(axis=1)
        upper_bound = common / max_lens[cand_idx]
        keep = upper_bound > cutoff
        cand_idx = cand_idx[keep]
        if cand_idx.size == 0:
            continue

        # Order candidates by descending AA-intersection bound to hit >cutoff early
        order = np.argsort(-upper_bound[keep])
        best_id = -1.0
        best_pdb = ""
        best_split = ""
        for idx in cand_idx[order]:
            ident = _global_identity(_W_ALIGNER, seq, _W_TARGET_SEQS[idx])
            if ident > best_id:
                best_id = ident
                best_pdb = _W_TARGET_PDBS[idx]
                best_split = _W_TARGET_SPLITS[idx]
            if best_id > cutoff:
                # Found a confirmed violation; stop early for this unique sequence
                break

        if best_id > cutoff:
            results.append((seq_key, best_pdb, best_split, best_id, "global_identity"))

    return results


def _find_violating_source_pdbs(
    df: pd.DataFrame,
    source_split: str,
    target_splits: Sequence[str],
    cutoff: float,
    min_chain_len: int = 30,
    workers: Optional[int] = None,
) -> pd.DataFrame:
    """Identify all complexes in `source_split` leaking to `target_splits`."""
    source_df = df[df["new_split"] == source_split]
    target_df = df[df["new_split"].isin(target_splits)]

    # Deduplicate sequences on both sides to avoid redundant identical alignments
    target_seq_to_rep: Dict[str, Tuple[str, str]] = {}
    target_chain_to_rep: Dict[str, Tuple[str, str]] = {}
    for pdb, row in target_df.iterrows():
        raw_seq = "" if pd.isna(row["seq"]) else str(row["seq"])
        clean_seq = _sanitize_seq(raw_seq)
        split = str(row["new_split"])
        if clean_seq and clean_seq not in target_seq_to_rep:
            target_seq_to_rep[clean_seq] = (str(pdb), split)
        if min_chain_len > 0 and raw_seq:
            for chain in raw_seq.split(":"):
                if len(chain) >= min_chain_len and chain not in target_chain_to_rep:
                    target_chain_to_rep[chain] = (str(pdb), split)

    target_seqs = list(target_seq_to_rep.keys())
    target_pdbs = [target_seq_to_rep[s][0] for s in target_seqs]
    target_split_labels = [target_seq_to_rep[s][1] for s in target_seqs]
    target_counts = (
        np.vstack([_seq_to_counts(s) for s in target_seqs])
        if target_seqs
        else np.zeros((0, len(_AA_ALPHABET)), dtype=np.int32)
    )
    target_lens = np.array([len(s) for s in target_seqs], dtype=np.int32)

    source_seq_groups: Dict[str, List[str]] = {}
    for pdb, row in source_df.iterrows():
        raw_seq = "" if pd.isna(row["seq"]) else str(row["seq"])
        clean_seq = _sanitize_seq(raw_seq)
        if clean_seq:
            source_seq_groups.setdefault(clean_seq, []).append(str(pdb))

    # Step 1: Global Needleman-Wunsch check across all categories
    unique_source_items = [
        (seq, seq, _seq_to_counts(seq)) for seq in source_seq_groups.keys()
    ]
    n_workers = workers if workers is not None else (os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(unique_source_items) or 1))

    seq_violations: Dict[str, Tuple[str, str, float, str]] = {}
    if unique_source_items and target_seqs:
        if n_workers == 1:
            _init_worker(
                target_pdbs,
                target_split_labels,
                target_seqs,
                target_counts,
                target_lens,
                cutoff,
            )
            for seq_key, mpdb, msplit, ident, reason in _check_source_chunk(unique_source_items):
                seq_violations[seq_key] = (mpdb, msplit, ident, reason)
        else:
            chunk_size = max(1, (len(unique_source_items) + n_workers * 4 - 1) // (n_workers * 4))
            chunks = [
                unique_source_items[i : i + chunk_size]
                for i in range(0, len(unique_source_items), chunk_size)
            ]
            with Pool(
                processes=n_workers,
                initializer=_init_worker,
                initargs=(
                    target_pdbs,
                    target_split_labels,
                    target_seqs,
                    target_counts,
                    target_lens,
                    cutoff,
                ),
            ) as pool:
                for chunk_res in pool.imap_unordered(_check_source_chunk, chunks):
                    for seq_key, mpdb, msplit, ident, reason in chunk_res:
                        seq_violations[seq_key] = (mpdb, msplit, ident, reason)

    records: List[Dict[str, object]] = []
    flagged_pdbs = set()
    for seq_key, (mpdb, msplit, ident, reason) in seq_violations.items():
        for spdb in source_seq_groups[seq_key]:
            flagged_pdbs.add(spdb)
            records.append(
                {
                    "pdb": spdb,
                    "removed_from_split": source_split,
                    "matched_pdb": mpdb,
                    "matched_split": msplit,
                    "identity": round(ident, 4),
                    "reason": reason,
                }
            )

    # Step 2: Exact monomer-chain check for multi-chain ':' entries
    if min_chain_len > 0 and target_chain_to_rep:
        for pdb, row in source_df.iterrows():
            spdb = str(pdb)
            if spdb in flagged_pdbs:
                continue
            raw_seq = "" if pd.isna(row["seq"]) else str(row["seq"])
            for chain in raw_seq.split(":"):
                if len(chain) >= min_chain_len and chain in target_chain_to_rep:
                    mpdb, msplit = target_chain_to_rep[chain]
                    flagged_pdbs.add(spdb)
                    records.append(
                        {
                            "pdb": spdb,
                            "removed_from_split": source_split,
                            "matched_pdb": mpdb,
                            "matched_split": msplit,
                            "identity": 1.0,
                            "reason": "exact_chain",
                        }
                    )
                    break

    return pd.DataFrame(
        records,
        columns=[
            "pdb",
            "removed_from_split",
            "matched_pdb",
            "matched_split",
            "identity",
            "reason",
        ],
    )


def find_violating_train_pdbs(
    df: pd.DataFrame,
    cutoff: float = 0.5,
    min_chain_len: int = 30,
    workers: Optional[int] = None,
) -> pd.DataFrame:
    """Identify all `train` complexes leaking sequence similarity to `val`/`test`."""
    return _find_violating_source_pdbs(
        df,
        source_split="train",
        target_splits=("val", "test"),
        cutoff=cutoff,
        min_chain_len=min_chain_len,
        workers=workers,
    )


def find_violating_val_pdbs(
    df: pd.DataFrame,
    cutoff: float = 0.9,
    min_chain_len: int = 30,
    workers: Optional[int] = None,
) -> pd.DataFrame:
    """Identify all `val` complexes leaking sequence similarity to `test`."""
    return _find_violating_source_pdbs(
        df,
        source_split="val",
        target_splits=("test",),
        cutoff=cutoff,
        min_chain_len=min_chain_len,
        workers=workers,
    )


def remove_leaked_complexes(
    df: pd.DataFrame,
    train_cutoff: float = 0.5,
    val_test_cutoff: float = 0.9,
    min_chain_len: int = 30,
    workers: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clear `new_split` for violating `train` (vs val/test) and `val` (vs test) entries."""
    train_viol = find_violating_train_pdbs(
        df, cutoff=train_cutoff, min_chain_len=min_chain_len, workers=workers
    )
    val_viol = find_violating_val_pdbs(
        df, cutoff=val_test_cutoff, min_chain_len=min_chain_len, workers=workers
    )
    violations = pd.concat([train_viol, val_viol], ignore_index=True)

    cleaned = df.copy()
    if not violations.empty:
        cleaned.loc[violations["pdb"].values, "new_split"] = np.nan
    return cleaned, violations


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Filter protein sequence leakage from LP-PDBBind train (vs val/test) "
            "and val (vs test) splits across all protein categories."
        )
    )
    parser.add_argument(
        "--input",
        default="dataset/LP_PDBBind.csv",
        help="Path to input LP_PDBBind.csv (default: dataset/LP_PDBBind.csv)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write filtered CSV (defaults to overwriting --input unless --check-only)",
    )
    parser.add_argument(
        "--train-cutoff",
        "--cutoff",
        dest="train_cutoff",
        type=float,
        default=0.5,
        help="Maximum allowed global sequence identity between train and val/test (default: 0.5)",
    )
    parser.add_argument(
        "--val-test-cutoff",
        type=float,
        default=0.9,
        help="Maximum allowed global sequence identity between val and test (default: 0.9)",
    )
    parser.add_argument(
        "--min-chain-len",
        type=int,
        default=30,
        help="Minimum chain length for exact monomer-chain match across ':'-joined multimers (default: 30; 0 to disable)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel worker processes (default: CPU count)",
    )
    parser.add_argument(
        "--save-violations",
        default=None,
        help="Optional path to save the CSV of removed train/val complexes",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check for violations without modifying any CSV",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input, index_col=0)
    before_counts = df["new_split"].value_counts(dropna=False).to_dict()
    cleaned, violations = remove_leaked_complexes(
        df,
        train_cutoff=args.train_cutoff,
        val_test_cutoff=args.val_test_cutoff,
        min_chain_len=args.min_chain_len,
        workers=args.workers,
    )

    print(f"Found {len(violations)} total violating complexes:")
    for split, cutoff in [("train", args.train_cutoff), ("val", args.val_test_cutoff)]:
        sub = violations[violations["removed_from_split"] == split]
        rc = Counter(sub["reason"]) if not sub.empty else Counter()
        print(
            f"  - {split}: {len(sub)} total "
            f"(global identity > {cutoff}: {rc.get('global_identity', 0)}, "
            f"exact chain >= {args.min_chain_len} aa: {rc.get('exact_chain', 0)})"
        )

    if args.save_violations:
        violations.to_csv(args.save_violations, index=False)
        print(f"Saved violations table to {args.save_violations}")

    if args.check_only:
        if len(violations) > 0:
            raise SystemExit(1)
        print("Check passed: 0 leaking train or val complexes.")
        return

    out_path = args.output or args.input
    cleaned.to_csv(out_path)
    after_counts = cleaned["new_split"].value_counts(dropna=False).to_dict()
    print(f"Updated split written to {out_path}")
    print(f"  Before: {before_counts}")
    print(f"  After:  {after_counts}")


if __name__ == "__main__":
    main()
