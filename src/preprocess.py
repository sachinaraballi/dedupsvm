"""
src/preprocess.py — Record normalization for people data.

ML Design Principle: Preprocessing must be deterministic and stateless.
All normalization functions here take a string → string with no learned
parameters. Learned parameters (e.g., StandardScaler mean/std) belong inside
sklearn Pipelines to prevent data leakage from train to test.

Why normalize before computing similarity?
  "Jon Smith" vs "jon smith" should score 1.0 (identical after normalization),
  not ~0.9 (due to case mismatch). Normalizing first removes trivial variation
  that would otherwise add noise to the feature vectors, making the SVM's
  task harder without adding genuine discriminative signal.
"""

import re
import unicodedata


# ── Name ──────────────────────────────────────────────────────────────────────

def normalize_name(name: str) -> str:
    """
    Lowercase, strip accents/punctuation, collapse whitespace.

    FEBRL data contains OCR-like errors (e.g. 'kristina' → 'krustyna').
    We intentionally do NOT correct these errors — the similarity metrics
    in features.py are designed to handle them. Over-normalizing would mask
    the signal the SVM needs to differentiate near-misses from true matches.
    """
    if not name:
        return ""
    # Normalize unicode (ü → u, ñ → n, etc.) to ASCII
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = name.lower().strip()
    # Remove punctuation except hyphens (hyphenated surnames are meaningful)
    name = re.sub(r"[^\w\s\-]", "", name)
    # Collapse multiple spaces into one
    name = re.sub(r"\s+", " ", name)
    return name


# ── Date of Birth ─────────────────────────────────────────────────────────────

def normalize_dob(dob: str) -> str:
    """
    Normalize date of birth to YYYYMMDD string.

    FEBRL DOB is stored as YYYYMMDD. We keep it as-is but strip non-digits
    so that partial matches and transposition errors are detectable by the
    similarity metrics. For example '19870523' vs '19870532' (day/month
    transposition) should give high but not perfect similarity.
    """
    if not dob:
        return ""
    # Keep only digits — handles formats like '1987-05-23' or '1987/05/23'
    digits = re.sub(r"\D", "", str(dob).strip())
    return digits  # e.g. '19870523'


# ── Identifier (Social Security / National ID) ───────────────────────────────

def normalize_identifier(identifier: str) -> str:
    """
    Normalize a numeric or alphanumeric identifier.

    FEBRL's soc_sec_id is a 9-char alphanumeric string subject to OCR errors.
    We lowercase and strip whitespace only — hyphens/dashes are preserved
    since their presence/absence varies across records for the same person.
    We do NOT strip non-digits because the field may be alphanumeric.
    """
    if not identifier:
        return ""
    return str(identifier).lower().strip()


# ── Address ───────────────────────────────────────────────────────────────────

def normalize_address(address: str) -> str:
    """
    Lowercase address text, expand common abbreviations to canonical form.

    Expanding abbreviations (St → Street) ensures that 'Oak St' and
    'Oak Street' yield a near-perfect similarity score. Without this step,
    the token-sort and Levenshtein metrics would incorrectly penalize
    abbreviation differences, diluting the real signal.
    """
    if not address:
        return ""
    address = address.lower().strip()
    address = re.sub(r"\s+", " ", address)

    # Map common US address abbreviations to their canonical spelling.
    # Direction: abbreviated → expanded (canonical form is the longer version,
    # which is less ambiguous and more consistent across data sources).
    abbrev_map = {
        r"\bst\b":    "street",
        r"\bave\b":   "avenue",
        r"\bblvd\b":  "boulevard",
        r"\bdr\b":    "drive",
        r"\brd\b":    "road",
        r"\bln\b":    "lane",
        r"\bct\b":    "court",
        r"\bpl\b":    "place",
        r"\bapt\b":   "apartment",
        r"\bste\b":   "suite",
        r"\bhwy\b":   "highway",
    }
    for pattern, replacement in abbrev_map.items():
        address = re.sub(pattern, replacement, address)
    return address


# ── Record ────────────────────────────────────────────────────────────────────

def normalize_record(record: dict) -> dict:
    """
    Apply field-level normalization to a single person record dict.

    Returns a new dict with the same keys but normalized string values.
    None/missing values are preserved as empty strings so downstream
    feature code can detect and handle them uniformly.

    Expected keys: full_name, date_of_birth, identifier, address
    """
    return {
        "full_name":     normalize_name(record.get("full_name") or ""),
        "date_of_birth": normalize_dob(record.get("date_of_birth") or ""),
        "identifier":    normalize_identifier(record.get("identifier") or ""),
        "address":       normalize_address(record.get("address") or ""),
    }
