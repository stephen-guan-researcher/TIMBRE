#!/usr/bin/env python3
"""Stream-filter the fixed AULF 2019/2020 news files by calendar date."""
import argparse
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T")
DEDUP_FIELDS = ("link", "publication_time", "full_article", "title", "summary")


def objects(path):
    decoder, buffer, position = json.JSONDecoder(), "", 0
    with path.open(encoding="utf-8") as stream:
        while True:
            chunk = stream.read(1 << 20)
            if chunk:
                buffer += chunk
            while True:
                while position < len(buffer) and (buffer[position].isspace() or buffer[position] in "[,"):
                    position += 1
                if position < len(buffer) and buffer[position] == "]":
                    position += 1
                    break
                try:
                    value, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    break
                yield value
                position = end
            if position > (1 << 20):
                buffer, position = buffer[position:], 0
            if not chunk:
                break
    if buffer[position:].strip() not in ("", "]"):
        raise ValueError(f"unparsed JSON tail in {path}")


def calendar_day(value):
    if not isinstance(value, str):
        return None
    match = DATE_RE.match(value)
    if not match:
        return None
    try:
        return date(*(int(item) for item in match.groups()))
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarantine", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.quarantine, args.result):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.quarantine.parent.mkdir(parents=True, exist_ok=True)

    lower, upper = date(2019, 1, 1), date(2021, 1, 1)
    seen, counts = set(), Counter()
    kept_min = kept_max = None
    with args.output.open("w", encoding="utf-8") as kept, args.quarantine.open("w", encoding="utf-8") as bad:
        for source in args.input:
            for index, record in enumerate(objects(source)):
                counts["input_records"] += 1
                day = calendar_day(record.get("publication_time")) if isinstance(record, dict) else None
                if day is None:
                    counts["invalid_date_records"] += 1
                    bad.write(json.dumps({"source_file": str(source.resolve()), "source_index": index,
                                          "record": record}, ensure_ascii=False) + "\n")
                    continue
                if not lower <= day < upper:
                    counts["outside_calendar_range_records"] += 1
                    continue
                key = tuple(record.get(field) for field in DEDUP_FIELDS)
                if key in seen:
                    counts["exact_duplicate_records"] += 1
                    continue
                seen.add(key)
                enriched = dict(record)
                enriched["source_file"] = str(source.resolve())
                enriched["source_index"] = index
                kept.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                counts["retained_records"] += 1
                kept_min = day if kept_min is None or day < kept_min else kept_min
                kept_max = day if kept_max is None or day > kept_max else kept_max
    result = {"status": "filtered_train_calendar_dates_ready",
              "inputs": [str(path.resolve()) for path in args.input],
              "output": str(args.output.resolve()), "quarantine": str(args.quarantine.resolve()),
              "calendar_filter": "2019-01-01 <= publication calendar date < 2021-01-01",
              "dedup_fields": list(DEDUP_FIELDS), "source_order": "2019 then 2020; original record order",
              "counts": dict(counts), "retained_date_min": kept_min.isoformat() if kept_min else None,
              "retained_date_max": kept_max.isoformat() if kept_max else None,
              "limitations": ["Publication timestamp timezone and revision time remain unauthenticated.",
                              "Each forecast origin must still retain only records with publication calendar date < target date."]}
    args.result.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
