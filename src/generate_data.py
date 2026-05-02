"""
Generate synthetic people data with realistic duplicates for SVM training.

Outputs:
  data/raw_people.csv       - base + duplicate records with original_id tracking
  data/training_pairs.csv   - labeled feature-vector pairs (label=1 duplicate, 0 not)

Run: python -m src.generate_data
"""
import random
import re
import csv
import pathlib
import string
from dataclasses import dataclass, field, asdict

from faker import Faker
import pandas as pd

from src.features import extract_features, FEATURE_NAMES

SEED = 42
N_BASE = 1000
N_DUPLICATES_PER_BASE = 1        # on average; some get 0, some get 2
NEG_TO_POS_RATIO = 3

fake = Faker("en_US")
Faker.seed(SEED)
random.seed(SEED)


@dataclass
class PersonRecord:
    record_id: str
    original_id: str           # same as record_id for originals
    full_name: str
    email: str
    phone: str
    address: str


# ──────────────────────────────────────────────
# Corruption helpers
# ──────────────────────────────────────────────

def _typo(s: str) -> str:
    """Insert one random character substitution."""
    if len(s) < 2:
        return s
    idx = random.randint(0, len(s) - 1)
    replacement = random.choice(string.ascii_lowercase)
    return s[:idx] + replacement + s[idx + 1:]


def corrupt_name(name: str) -> str:
    ops = [
        lambda n: n,                                           # no change
        lambda n: " ".join(reversed(n.split())),              # swap first/last
        lambda n: n.split()[0][0] + ". " + " ".join(n.split()[1:]),  # initial
        lambda n: _typo(n),                                   # typo
        lambda n: n + " Jr.",                                  # suffix
        lambda n: n.replace("-", " "),                        # unhyphenate
    ]
    return random.choice(ops)(name)


def corrupt_email(email: str) -> str:
    local, _, domain = email.partition("@")
    domain_swaps = {
        "gmail.com": "googlemail.com",
        "yahoo.com": "ymail.com",
        "hotmail.com": "outlook.com",
    }
    ops = [
        lambda e: e,
        lambda e: e.replace(".", "_"),
        lambda e: local + "1@" + domain,
        lambda e: local + "@" + domain_swaps.get(domain, domain),
        lambda e: local.upper() + "@" + domain,
    ]
    return random.choice(ops)(email)


def corrupt_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone)
    formats = [
        lambda d: d,
        lambda d: f"({d[:3]}) {d[3:6]}-{d[6:]}",
        lambda d: f"+1{d}",
        lambda d: f"{d[:3]}.{d[3:6]}.{d[6:]}",
        lambda d: d[:3] + "-" + d[3:6] + "-" + d[6:],
    ]
    return random.choice(formats)(digits)


def corrupt_address(address: str) -> str:
    ops = [
        lambda a: a,
        lambda a: a.replace("Street", "St").replace("Avenue", "Ave")
                   .replace("Boulevard", "Blvd").replace("Drive", "Dr"),
        lambda a: a.replace("Apt", "Suite").replace("Suite", "Apt"),
        lambda a: re.sub(r",\s*\d{5}(-\d{4})?$", "", a),     # strip zip
        lambda a: a.replace(" Road", " Rd").replace(" Lane", " Ln"),
    ]
    return random.choice(ops)(address)


# ──────────────────────────────────────────────
# Data generation
# ──────────────────────────────────────────────

def generate_base_records(n: int) -> list[PersonRecord]:
    records = []
    for i in range(n):
        rid = f"R{i:05d}"
        name = fake.name()
        email = fake.email()
        phone = fake.phone_number()
        address = fake.address().replace("\n", ", ")
        records.append(PersonRecord(
            record_id=rid,
            original_id=rid,
            full_name=name,
            email=email,
            phone=phone,
            address=address,
        ))
    return records


def generate_duplicate(original: PersonRecord, dup_idx: int) -> PersonRecord:
    did = f"{original.record_id}_D{dup_idx}"
    # Apply corruptions to 1–3 fields randomly
    fields_to_corrupt = random.sample(["name", "email", "phone", "address"],
                                      k=random.randint(1, 3))
    name = corrupt_name(original.full_name) if "name" in fields_to_corrupt else original.full_name
    email = corrupt_email(original.email)   if "email" in fields_to_corrupt else original.email
    phone = corrupt_phone(original.phone)   if "phone" in fields_to_corrupt else original.phone
    address = corrupt_address(original.address) if "address" in fields_to_corrupt else original.address
    return PersonRecord(
        record_id=did,
        original_id=original.original_id,
        full_name=name,
        email=email,
        phone=phone,
        address=address,
    )


def build_all_records(base: list[PersonRecord]) -> list[PersonRecord]:
    all_records = list(base)
    for rec in base:
        # 70% chance to have exactly 1 duplicate, 20% chance 2, 10% chance 0
        n_dups = random.choices([0, 1, 2], weights=[0.1, 0.7, 0.2])[0]
        for i in range(n_dups):
            all_records.append(generate_duplicate(rec, i))
    return all_records


# ──────────────────────────────────────────────
# Pair construction
# ──────────────────────────────────────────────

def build_training_pairs(
    all_records: list[PersonRecord],
) -> list[dict]:
    # Index by record_id for quick lookup
    by_id = {r.record_id: r for r in all_records}

    # Positive pairs: (original, duplicate)
    positive_pairs = []
    # Group by original_id
    from collections import defaultdict
    groups: dict[str, list[str]] = defaultdict(list)
    for r in all_records:
        groups[r.original_id].append(r.record_id)

    for orig_id, members in groups.items():
        if len(members) < 2:
            continue
        # pair original with each duplicate
        base_id = orig_id
        for dup_id in members:
            if dup_id != base_id:
                positive_pairs.append((base_id, dup_id, 1))

    # Negative pairs: random cross-group pairs
    all_ids = [r.record_id for r in all_records]
    orig_of = {r.record_id: r.original_id for r in all_records}
    n_neg = len(positive_pairs) * NEG_TO_POS_RATIO
    neg_pairs = []
    attempts = 0
    seen = set()
    while len(neg_pairs) < n_neg and attempts < n_neg * 20:
        attempts += 1
        a, b = random.sample(all_ids, 2)
        if orig_of[a] == orig_of[b]:
            continue
        key = tuple(sorted([a, b]))
        if key in seen:
            continue
        seen.add(key)
        neg_pairs.append((a, b, 0))

    all_pairs = positive_pairs + neg_pairs
    random.shuffle(all_pairs)

    rows = []
    for id_a, id_b, label in all_pairs:
        rec_a = asdict(by_id[id_a])
        rec_b = asdict(by_id[id_b])
        feats = extract_features(rec_a, rec_b)
        row = {"id_a": id_a, "id_b": id_b}
        row.update(dict(zip(FEATURE_NAMES, feats)))
        row["label"] = label
        rows.append(row)
    return rows


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    out_dir = pathlib.Path("data")
    out_dir.mkdir(exist_ok=True)

    print(f"Generating {N_BASE} base records...")
    base = generate_base_records(N_BASE)

    print("Generating duplicates...")
    all_records = build_all_records(base)
    print(f"Total records (base + duplicates): {len(all_records)}")

    # Save raw people data
    raw_path = out_dir / "raw_people.csv"
    df_raw = pd.DataFrame([asdict(r) for r in all_records])
    df_raw.to_csv(raw_path, index=False)
    print(f"Saved {len(df_raw)} records → {raw_path}")

    # Build and save training pairs
    print("Building training pairs...")
    pairs = build_training_pairs(all_records)
    df_pairs = pd.DataFrame(pairs)
    pairs_path = out_dir / "training_pairs.csv"
    df_pairs.to_csv(pairs_path, index=False)
    n_pos = df_pairs["label"].sum()
    n_neg = len(df_pairs) - n_pos
    print(f"Training pairs: {len(df_pairs)} total — {n_pos} positive, {n_neg} negative")
    print(f"Saved → {pairs_path}")


if __name__ == "__main__":
    main()
