"""
src/data_loader.py — Load FEBRL4 benchmark data and build a challenging training set.

Why FEBRL4 previously gave 100% accuracy (and why we fix it here):
  The previous approach had two problems:
    1. It included `soc_sec_id` as a feature — in FEBRL4 this field is copied
       identically into every duplicate with zero noise. It's a perfect lookup key,
       not a deduplication challenge. We exclude it entirely.
    2. It relied on blocking to generate candidate pairs. Blocking filtered out
       the 18.4% of true matches with the most severe name corruption — exactly
       the hard cases where a classifier needs to work. Easy cases remained.

  The fix:
    - Features use ONLY name, DOB, and address (no identifier)
    - ALL 5,000 true matches are included as positives (no blocking exclusions)
    - Negatives include "hard negatives": different people with similar names
      and/or same suburb — the type of pair that causes real false positives

What to expect after this fix:
  - F1 ≈ 0.85–0.95 (realistic for name+DOB+address deduplication)
  - Some hard positives (heavily corrupted duplicates) will be misclassified
  - Some hard negatives (different people, same suburb) may cause false positives
  - This is exactly what real deduplication looks like

Run: python -m src.data_loader
"""

import re
import random
import pathlib
import pandas as pd
import numpy as np
from rapidfuzz.distance import JaroWinkler
from recordlinkage.datasets import load_febrl4

from src.features import extract_features, FEATURE_NAMES

# ── Constants ─────────────────────────────────────────────────────────────────
SEED = 42
# Ratio of negative-to-positive pairs in the final training set.
# 1:10 reflects that real deduplication datasets are heavily imbalanced —
# most pairs of records are NOT the same person.
NEG_TO_POS_RATIO = 10
# Name similarity threshold above which we consider a non-match pair a "hard negative".
# Pairs above this threshold (different people, similar names) are the primary
# source of false positives in real systems.
HARD_NEG_NAME_THRESHOLD = 0.70

DATA_DIR = pathlib.Path("data")


# ── Field mapping ─────────────────────────────────────────────────────────────

def _row_to_record(row: pd.Series) -> dict:
    """
    Map a FEBRL4 DataFrame row to the canonical person record format.

    We deliberately exclude soc_sec_id here. Including a unique identifier
    that is copied verbatim into duplicates would make the problem trivially
    solvable — defeating the purpose of training a classifier. In real-world
    deduplication, such reliable unique keys rarely exist across sources.
    """
    given   = str(row.get("given_name") or "").strip()
    surname = str(row.get("surname") or "").strip()
    full_name = " ".join(filter(None, [given, surname]))

    addr_parts = []
    for field in ["street_number", "address_1", "address_2", "suburb", "state", "postcode"]:
        val = row.get(field)
        if pd.notna(val) and str(val).strip():
            addr_parts.append(str(val).strip())
    address = " ".join(addr_parts)

    return {
        "full_name":     full_name or None,
        "identifier":    None,  # intentionally excluded from training features
        "date_of_birth": str(row.get("date_of_birth") or "").strip() or None,
        "address":       address or None,
    }


# ── EDA summary ───────────────────────────────────────────────────────────────

def print_eda(dfA: pd.DataFrame, dfB: pd.DataFrame, true_pairs: list) -> None:
    """
    Print data quality statistics before training.

    Understanding missing value rates and corruption levels is essential:
      - High missing rates → the missing-value indicator features matter more
      - Corruption rate in true matches → sets an upper bound on recall
      - Class balance → informs choice of class_weight and evaluation metric
    """
    combined = pd.concat([dfA, dfB])
    total = len(combined)
    n_pos = len(true_pairs)

    print("\n" + "═" * 60)
    print("  EXPLORATORY DATA ANALYSIS — FEBRL4")
    print("═" * 60)
    print(f"  Records in dfA:       {len(dfA):,}")
    print(f"  Records in dfB:       {len(dfB):,}")
    print(f"  Ground-truth matches: {n_pos:,}")
    print(f"  Match rate (A×B):     {n_pos / (len(dfA)*len(dfB)):.4%}")

    print("\n  Missing value rates per field (combined A+B):")
    for field in ["given_name", "surname", "date_of_birth", "address_1", "suburb", "postcode"]:
        if field in combined.columns:
            n_miss = combined[field].isna().sum()
            print(f"    {field:<20s}  {n_miss/total:.1%}  ({n_miss:,}/{total:,})")

    # Corruption analysis on true matches
    corrupted_name = corrupted_dob = corrupted_addr = missing_name = 0
    for a_id, b_id in true_pairs[:500]:  # sample for speed
        ra = _row_to_record(dfA.loc[a_id])
        rb = _row_to_record(dfB.loc[b_id])
        na = ra["full_name"] or ""
        nb = rb["full_name"] or ""
        if not na or not nb:
            missing_name += 1
        elif JaroWinkler.normalized_similarity(na.lower(), nb.lower()) < 0.9:
            corrupted_name += 1
        da, db = ra["date_of_birth"] or "", rb["date_of_birth"] or ""
        if da != db:
            corrupted_dob += 1
        aa, ab = ra["address"] or "", rb["address"] or ""
        if aa and ab and JaroWinkler.normalized_similarity(aa.lower(), ab.lower()) < 0.8:
            corrupted_addr += 1

    sample = min(500, n_pos)
    print(f"\n  Corruption in true matches (sampled {sample}):")
    print(f"    Name severely corrupted (<0.9 JW):  {corrupted_name/sample:.1%}")
    print(f"    Name missing (either side):         {missing_name/sample:.1%}")
    print(f"    DOB corrupted or missing:           {corrupted_dob/sample:.1%}")
    print(f"    Address severely corrupted (<0.8):  {corrupted_addr/sample:.1%}")
    print("═" * 60 + "\n")


# ── Negative sampling ─────────────────────────────────────────────────────────

def sample_hard_negatives(
    dfA: pd.DataFrame,
    dfB: pd.DataFrame,
    true_links_set: set,
    n_hard: int,
    n_easy: int,
    rng: random.Random,
) -> list[tuple]:
    """
    Sample negative pairs (different people) with a mix of hard and easy cases.

    Hard negatives:
      Different people with similar first names AND same suburb.
      These are the pairs that confuse classifiers: a person named
      "michael johnson" living in "springwood" vs a different "michael
      johnson" in the same suburb. Without these, the model learns a too-easy
      decision boundary that fails on real-world similar-name confusions.

    Easy negatives:
      Completely random pairs. These teach the model what clear non-matches
      look like and anchor the negative side of the decision boundary.

    Mixing both (50/50) prevents the model from being overfit to only hard
    cases (which would hurt its ability to quickly reject clear non-matches)
    while ensuring it can handle the hard cases.
    """
    a_ids = list(dfA.index)
    b_ids = list(dfB.index)

    # Build suburb index for fast lookup of potential hard negatives
    suburb_to_b = {}
    for b_id in dfB.index:
        suburb = str(dfB.loc[b_id, "suburb"] or "").strip().lower()
        if suburb:
            suburb_to_b.setdefault(suburb, []).append(b_id)

    # ── Hard negatives ────────────────────────────────────────────────────────
    hard_negs = []
    seen = set()
    attempts = 0
    max_attempts = n_hard * 50

    while len(hard_negs) < n_hard and attempts < max_attempts:
        attempts += 1
        # Pick a random record from A
        a_id = rng.choice(a_ids)
        given_a = str(dfA.loc[a_id, "given_name"] or "").lower().strip()
        suburb_a = str(dfA.loc[a_id, "suburb"] or "").lower().strip()

        if not given_a or not suburb_a:
            continue

        # Look for a B record in the same suburb with a similar given name
        candidates_b = suburb_to_b.get(suburb_a, [])
        if not candidates_b:
            continue

        b_id = rng.choice(candidates_b)
        given_b = str(dfB.loc[b_id, "given_name"] or "").lower().strip()

        if not given_b:
            continue

        # Ensure it's a genuine non-match
        if (a_id, b_id) in true_links_set:
            continue

        # Ensure name similarity exceeds threshold (makes it a "confusing" pair)
        name_sim = JaroWinkler.normalized_similarity(given_a, given_b)
        if name_sim < HARD_NEG_NAME_THRESHOLD:
            continue

        key = (a_id, b_id)
        if key in seen:
            continue
        seen.add(key)
        hard_negs.append((a_id, b_id, 0))

    # ── Easy negatives ────────────────────────────────────────────────────────
    easy_negs = []
    easy_seen = set(seen)
    attempts = 0
    while len(easy_negs) < n_easy and attempts < n_easy * 20:
        attempts += 1
        a_id = rng.choice(a_ids)
        b_id = rng.choice(b_ids)
        if (a_id, b_id) in true_links_set:
            continue
        key = (a_id, b_id)
        if key in easy_seen:
            continue
        easy_seen.add(key)
        easy_negs.append((a_id, b_id, 0))

    print(f"  Hard negatives (same suburb, similar name): {len(hard_negs):,}")
    print(f"  Easy negatives (random pairs):              {len(easy_negs):,}")
    return hard_negs + easy_negs


# ── Pair construction ─────────────────────────────────────────────────────────

def build_training_pairs(
    dfA: pd.DataFrame,
    dfB: pd.DataFrame,
    true_pairs: list,
    true_links_set: set,
    rng: random.Random,
) -> pd.DataFrame:
    """
    Build the labeled training pair DataFrame.

    ALL 5,000 true matches are included as positives — including the 18.4% that
    would have been blocked away by a surname-based blocking step. Those are the
    hardest cases (severely corrupted names/addresses) and they are crucial for
    evaluating the model's true limits.

    Negatives: 50% hard (similar names, same suburb) + 50% easy (random).
    """
    n_pos = len(true_pairs)
    n_neg_total = n_pos * NEG_TO_POS_RATIO
    n_hard = n_neg_total // 2
    n_easy = n_neg_total - n_hard

    print(f"\n  Positive pairs (ALL ground-truth matches): {n_pos:,}")
    print(f"  Sampling {n_neg_total:,} negatives ({n_hard:,} hard + {n_easy:,} easy)...")

    negatives = sample_hard_negatives(dfA, dfB, true_links_set, n_hard, n_easy, rng)
    all_pairs = [(a, b, 1) for a, b in true_pairs] + negatives
    rng.shuffle(all_pairs)

    print(f"\n  Computing {len(all_pairs):,} feature vectors...")
    rows = []
    for i, (id_a, id_b, label) in enumerate(all_pairs):
        rec_a = _row_to_record(dfA.loc[id_a])
        rec_b = _row_to_record(dfB.loc[id_b])
        feats = extract_features(rec_a, rec_b)
        row = {"id_a": id_a, "id_b": id_b}
        row.update(dict(zip(FEATURE_NAMES, feats)))
        row["label"] = label
        rows.append(row)
        if (i + 1) % 10000 == 0:
            print(f"    ... {i+1:,}/{len(all_pairs):,}")

    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    rng = random.Random(SEED)

    print("Loading FEBRL4 dataset...")
    dfA, dfB = load_febrl4()

    # Extract ground-truth links from FEBRL4's record ID naming convention.
    # IDs in dfB follow the pattern 'rec-N-dup-K'; the matching record in dfA
    # has ID 'rec-N-org'. We reconstruct the true link set from this pattern.
    true_pairs = []
    for b_id in dfB.index:
        a_id = re.sub(r"-dup-\d+$", "-org", b_id)
        if a_id in dfA.index:
            true_pairs.append((a_id, b_id))
    true_links_set = set(true_pairs)
    print(f"  Ground-truth matches: {len(true_pairs):,}")

    print_eda(dfA, dfB, true_pairs)

    # Save raw records for inspection / API use
    raw_records = []
    for df, source in [(dfA, "A"), (dfB, "B")]:
        for rec_id, row in df.iterrows():
            r = _row_to_record(row)
            r["record_id"] = rec_id
            r["source"] = source
            raw_records.append(r)
    raw_df = pd.DataFrame(raw_records).set_index("record_id")
    raw_df.to_csv(DATA_DIR / "raw_people.csv")
    print(f"Saved {len(raw_df):,} raw records → {DATA_DIR / 'raw_people.csv'}")

    print("\nBuilding labeled training pairs...")
    pairs_df = build_training_pairs(dfA, dfB, true_pairs, true_links_set, rng)

    pairs_path = DATA_DIR / "training_pairs.csv"
    pairs_df.to_csv(pairs_path, index=False)

    n_pos = int(pairs_df["label"].sum())
    n_neg = len(pairs_df) - n_pos
    print(f"\nTraining pairs saved → {pairs_path}")
    print(f"  Total: {len(pairs_df):,}  |  Positive: {n_pos:,}  |  Negative: {n_neg:,}")
    print(f"  Class ratio (neg:pos) = {n_neg/max(n_pos,1):.1f}:1")
    print(f"\n  Key difference from previous run:")
    print(f"  → Identifier (soc_sec_id) excluded from features")
    print(f"  → All {n_pos:,} true matches included (no blocking exclusions)")
    print(f"  → Hard negatives (similar names) included for realistic evaluation")


if __name__ == "__main__":
    main()
