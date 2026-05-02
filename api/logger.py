"""
Append-only structured JSON line logger for prediction requests.
Crash-safe: each prediction is flushed immediately.
"""
import json
import pathlib

LOG_PATH = pathlib.Path("logs/predictions.jsonl")


def write_log(entry: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")
        f.flush()


def read_logs(limit: int = 100, offset: int = 0) -> list[dict]:
    if not LOG_PATH.exists():
        return []
    with LOG_PATH.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    selected = lines[offset: offset + limit]
    result = []
    for line in selected:
        line = line.strip()
        if line:
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return result


def count_logs() -> int:
    if not LOG_PATH.exists():
        return 0
    with LOG_PATH.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())
