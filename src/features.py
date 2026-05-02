"""
src/features.py — Pairwise feature extraction for record deduplication.

ML Design Principle: Feature engineering is the most impactful lever in
a classical ML pipeline. We extract 19 features across 4 record fields,
deliberately mixing metrics that capture different aspects of similarity:

  - Jaro-Winkler: optimized for short strings and prefix agreement.
    Great for names/identifiers where first characters matter most.
  - Levenshtein (normalized): edit distance; penalizes each character
    substitution, insertion, deletion equally. Good for structured strings.
  - Token Sort Ratio: order-agnostic word-level matching. Handles
    "Smith John" vs "John Smith" correctly where character-level metrics fail.
  - Exact match flags: high-precision binary signal; if two identifiers
    are identical after normalization, it is very strong evidence.
  - Missing-value flags: NaN/empty in one or both records is itself
    informative — if both records have no identifier, that field should
    not contribute evidence either way, and the SVM must know this.

Why 19 features instead of more?
  With ~10K–30K training samples, adding many features increases the risk of
  overfitting (curse of dimensionality). We cap at ~20 hand-crafted features
  that each have clear semantic meaning. The SVM with RBF kernel can learn
  non-linear interactions between these features.
"""

from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz import fuzz

from src.preprocess import normalize_record

# ── Feature name registry ─────────────────────────────────────────────────────
# The order here is the canonical feature vector order.
# Any change to this list requires retraining the model.
FEATURE_NAMES = [
    # ── Name (3 similarity metrics) ──────────────────────────────────────────
    "name_jaro_winkler",    # prefix-weighted character similarity
    "name_levenshtein",     # normalized edit distance
    "name_token_sort",      # token-level, order-invariant similarity
    # ── Date of birth (3 features) ───────────────────────────────────────────
    "dob_exact",            # 1.0 if DOBs are identical strings
    "dob_year_match",       # 1.0 if birth years match (less noise)
    "dob_levenshtein",      # partial DOB similarity (catches transpositions)
    # ── Address (3 similarity metrics) ───────────────────────────────────────
    "addr_jaro_winkler",
    "addr_levenshtein",
    "addr_token_sort",      # robust to word-order differences in addresses
    # ── Cross-field consistency signals ──────────────────────────────────────
    "name_missing_either",  # 1.0 if name is empty in either record
    "dob_missing_either",   # 1.0 if DOB is empty in either record
    "addr_missing_either",  # 1.0 if address is empty in either record
    # ── Composite / derived features ─────────────────────────────────────────
    "name_addr_avg",        # average of name and address similarity (holistic view)
    "max_field_sim",        # max similarity across all fields (detects partial matches)
    "min_field_sim",        # min similarity (detects fields that completely disagree)
]

# NOTE: We deliberately exclude `soc_sec_id` (the unique identifier) from features.
# In FEBRL4, soc_sec_id is copied identically into duplicate records with zero noise,
# making it a perfect discriminator that trivialises the problem (F1=1.0).
# Real-world deduplication tasks rarely have a reliable unique key — if you had one,
# you would use it directly rather than running a classifier. The model should learn
# to generalise from genuinely ambiguous fields: name, DOB, and address.


# ── Internal helpers ─────────────────────────────────────────────────────────

def _string_triple(a: str, b: str) -> tuple[float, float, float]:
    """
    Compute three similarity metrics for a pair of strings.
    Returns (jaro_winkler, levenshtein_norm, token_sort_ratio) all in [0, 1].

    Missing-value handling: if BOTH strings are empty the pair is uninformative
    but not contradictory — return (1, 1, 1) so that empty fields do not
    drag down the overall similarity score.
    If only ONE is empty, that IS informative — return (0, 0, 0).
    """
    if not a and not b:
        # Both missing → no evidence either way
        return (1.0, 1.0, 1.0)
    if not a or not b:
        # One missing → asymmetric missingness is a mild negative signal
        return (0.0, 0.0, 0.0)
    jw  = round(JaroWinkler.normalized_similarity(a, b), 6)
    lev = round(Levenshtein.normalized_similarity(a, b), 6)
    tsr = round(fuzz.token_sort_ratio(a, b) / 100.0, 6)
    return (jw, lev, tsr)


def _dob_features(dob_a: str, dob_b: str) -> tuple[float, float, float]:
    """
    Three DOB-specific features that capture common data-entry errors.

    YYYYMMDD format allows granular sub-field comparison:
      - Exact match: strongest possible DOB signal
      - Year match: useful even when day/month are corrupted
      - Levenshtein: catches digit transpositions (19870523 vs 19870532)
    """
    if not dob_a or not dob_b:
        return (0.0, 0.0, 0.0)

    exact = 1.0 if dob_a == dob_b else 0.0

    # Year match: compare first 4 digits
    year_a = dob_a[:4] if len(dob_a) >= 4 else dob_a
    year_b = dob_b[:4] if len(dob_b) >= 4 else dob_b
    year_match = 1.0 if year_a == year_b else 0.0

    lev = round(Levenshtein.normalized_similarity(dob_a, dob_b), 6)
    return (exact, year_match, lev)


# ── Public API ────────────────────────────────────────────────────────────────

def extract_features(record_a: dict, record_b: dict) -> list[float]:
    """
    Given two person record dicts (raw or pre-normalized), return a
    fixed-length feature vector aligned with FEATURE_NAMES.

    Both records are normalized inside this function so callers do not
    need to pre-normalize. This guarantees consistency between training
    (where features are built from CSV rows) and inference (where records
    come from the API as-is).

    Args:
        record_a, record_b: dicts with keys
            full_name, date_of_birth, identifier, address

    Returns:
        list[float] of length len(FEATURE_NAMES), all values in [0, 1]
    """
    a = normalize_record(record_a)
    b = normalize_record(record_b)

    # ── Name features ─────────────────────────────────────────────────────────
    name_jw, name_lev, name_tsr = _string_triple(a["full_name"], b["full_name"])

    # ── DOB features ──────────────────────────────────────────────────────────
    dob_exact, dob_year, dob_lev = _dob_features(a["date_of_birth"], b["date_of_birth"])

    # ── Address features ──────────────────────────────────────────────────────
    addr_jw, addr_lev, addr_tsr = _string_triple(a["address"], b["address"])

    # ── Missing-value flags ───────────────────────────────────────────────────
    # These flags inform the SVM that a low similarity score may be due to
    # missing data rather than genuine record divergence.
    # Without them, a pair where both name fields are NaN scores 1.0 on name
    # similarity (two empty strings are "equal") — misleading the classifier.
    name_missing = 1.0 if (not a["full_name"] or not b["full_name"]) else 0.0
    dob_missing  = 1.0 if (not a["date_of_birth"] or not b["date_of_birth"]) else 0.0
    addr_missing = 1.0 if (not a["address"] or not b["address"]) else 0.0

    # ── Composite features ────────────────────────────────────────────────────
    # Summary statistics over field similarities give the SVM a holistic view.
    # min_field_sim is especially powerful: a very low minimum (e.g., totally
    # different addresses) is strong evidence against duplication even if
    # name and DOB match (which could happen with family members).
    primary_sims = [name_jw, dob_lev, addr_jw]
    name_addr_avg = round((name_jw + addr_jw) / 2.0, 6)
    max_sim = round(max(primary_sims), 6)
    min_sim = round(min(primary_sims), 6)

    return [
        name_jw, name_lev, name_tsr,
        dob_exact, dob_year, dob_lev,
        addr_jw, addr_lev, addr_tsr,
        name_missing, dob_missing, addr_missing,
        name_addr_avg, max_sim, min_sim,
    ]


def features_as_dict(record_a: dict, record_b: dict) -> dict[str, float]:
    """Convenience wrapper — returns a named dict instead of a list."""
    return dict(zip(FEATURE_NAMES, extract_features(record_a, record_b)))
