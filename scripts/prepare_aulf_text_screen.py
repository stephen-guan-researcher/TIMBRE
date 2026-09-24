#!/usr/bin/env python3
"""Build the frozen AULF load/news screen; no model fitting or scoring."""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLICATION = re.compile(r'"publication_time"\s*:\s*"([^"\\]+)"')


def absolute(value):
    p = Path(value)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def days_between(first, last):
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def calendar(day, flags):
    year_length = (date(day.year + 1, 1, 1) - date(day.year, 1, 1)).days
    phases = [(day.timetuple().tm_yday - 1) / year_length, day.weekday() / 7, (day.month - 1) / 12]
    result = []
    for phase in phases:
        result += [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]
    return result + [(day.year - 2019) / 2, *flags]


def read_numeric(path, states, first, last, last_weather_day):
    data = {state: {} for state in states}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        required = ["State", "SETTLEMENTDATE", "TOTALDEMAND", "Is_Workday", "Is_Aus_Holiday"]
        if header[:5] != required:
            raise ValueError(f"Unexpected numeric CSV schema: {header}")
        weather_fields = header[header.index("Is_Aus_Holiday") + 1:]
        if len(weather_fields) != 8:
            raise ValueError(f"Plan requires eight historical weather fields: {weather_fields}")
        for source_row, row in enumerate(reader):
            stamp = datetime.fromisoformat(row["SETTLEMENTDATE"])
            day = stamp.date()
            if not first <= day <= last:
                raise ValueError(f"Numeric row date outside fixed 2019-2020 range: row {source_row}")
            state = row["State"]
            if state not in data:
                raise ValueError(f"Unexpected state {state}")
            if stamp.second or stamp.microsecond or stamp.minute not in (0, 30):
                raise ValueError(f"Not an original half-hour slot: {state} {stamp}")
            slot = stamp.hour * 2 + stamp.minute // 30
            load = float(row["TOTALDEMAND"])
            flags = [float(row["Is_Workday"]), float(row["Is_Aus_Holiday"])]
            weather = [float(row[name]) for name in weather_fields] if day <= last_weather_day else None
            if not np.isfinite([load, *flags]).all() or (weather is not None and not np.isfinite(weather).all()):
                raise ValueError(f"Nonfinite permitted numeric inputs: {state} {stamp}")
            entry = data[state].setdefault(day, {"load": np.empty(48), "weather": np.empty((48, 8)),
                                                "flags": np.empty((48, 2)), "seen": np.zeros(48, dtype=bool)})
            if entry["seen"][slot]:
                raise ValueError(f"Duplicate original half-hour: {state} {stamp}")
            entry["load"][slot], entry["flags"][slot] = load, flags
            if weather is not None:
                entry["weather"][slot] = weather
            entry["seen"][slot] = True
    expected_days = days_between(first, last)
    for state, state_data in data.items():
        if set(state_data) != set(expected_days):
            raise ValueError(f"Incomplete calendar coverage: {state}")
        for day, entry in state_data.items():
            if not entry["seen"].all():
                raise ValueError(f"Missing original half-hour observations: {state} {day}")
            if not np.all(entry["flags"] == entry["flags"][0]):
                raise ValueError(f"Calendar flags vary within target day: {state} {day}")
    return data, weather_fields


def read_news(path, required_days, train_origins, dev_origins):
    grouped = {day: [] for day in required_days}
    earliest, latest = min(required_days), max(required_days)
    parsed = 0
    with path.open() as handle:
        for source_row, line in enumerate(handle):
            # Inspect only the date field before decoding full title/summary/article.
            match = PUBLICATION.search(line)
            if match is None:
                raise ValueError(f"Missing publication_time field in clean JSONL row {source_row}")
            day = datetime.fromisoformat(match.group(1)).date()
            if day < earliest or day > latest or day not in grouped:
                continue
            row = json.loads(line)
            values = [row[name] for name in ("title", "summary", "full_article")]
            if not all(isinstance(v, str) for v in values):
                raise ValueError(f"News body fields must be full strings: row {source_row}")
            grouped[day].append("\n".join(values))
            parsed += 1
    daily = []
    for day in sorted(grouped):
        articles = grouped[day]
        text = "\n\n".join(articles)
        daily.append({"date": day.isoformat(), "text": text, "article_count": len(articles), "char_count": len(text)})
    train_news_days = sorted({origin - timedelta(days=i) for origin in train_origins for i in range(1, 8)})
    document = {"daily": daily, "train_news_days": [d.isoformat() for d in train_news_days],
                "train_origins": [d.isoformat() for d in train_origins], "dev_origins": [d.isoformat() for d in dev_origins],
                "publication_date_policy": "Source calendar date, used only at later-day origins; no timezone/revision certification",
                "field_order": ["title", "summary", "full_article"], "article_separator": "\n\n", "field_separator": "\n"}
    return document, {date.fromisoformat(row["date"]): row for row in daily}, parsed


def prepare_state(state, state_data, train_origins, dev_origins, news):
    last_train_day = train_origins[-1]
    fit_values = np.concatenate([state_data[d]["load"] for d in sorted(state_data) if d <= last_train_day])
    mean, std = float(fit_values.mean()), float(fit_values.std())
    if std == 0:
        std = 1.0
    if not np.isfinite([mean, std]).all():
        raise ValueError(f"Invalid TRAIN load scaler: {state}")
    arrays = {"mean": np.asarray(mean), "std": np.asarray(std)}
    for split, origins in [("train", train_origins), ("dev", dev_origins)]:
        numeric, calendars, metadata, y = [], [], [], []
        previous_day, previous_week, four_week_mean = [], [], []
        for origin in origins:
            history_days = [origin - timedelta(days=i) for i in range(28, 0, -1)]
            history = np.stack([(state_data[day]["load"] - mean) / std for day in history_days])
            same_weekdays = history[[21, 14, 7, 0]].mean(axis=0)  # D-7, D-14, D-21, D-28.
            day_statistics = np.column_stack([history.mean(axis=1), history.std(axis=1),
                                              history.min(axis=1), history.max(axis=1)])
            previous_weather = state_data[origin - timedelta(days=1)]["weather"].mean(axis=0)
            week_weather = np.stack([state_data[origin - timedelta(days=i)]["weather"] for i in range(1, 8)]).mean(axis=(0, 1))
            numeric.append(np.concatenate([history[-7:].ravel(), same_weekdays, day_statistics.ravel(), previous_weather, week_weather]))
            calendars.append(calendar(origin, state_data[origin]["flags"][0]))
            bins = [[origin - timedelta(days=1)], [origin - timedelta(days=i) for i in range(2, 8)]]
            meta = []
            for bin_days in bins:
                count = sum(news[d]["article_count"] for d in bin_days)
                chars = sum(news[d]["char_count"] for d in bin_days)
                meta.extend([count, chars, float(count == 0)])
            metadata.append(meta)
            y.append((state_data[origin]["load"] - mean) / std)
            if split == "dev":
                previous_day.append(history[-1])
                previous_week.append(history[-7])
                four_week_mean.append(same_weekdays)
        arrays.update({f"{split}_numeric": np.asarray(numeric), f"{split}_calendar": np.asarray(calendars),
                       f"{split}_metadata": np.asarray(metadata), f"{split}_y": np.asarray(y),
                       f"{split}_origin": np.asarray([d.isoformat() for d in origins])})
        if split == "dev":
            arrays.update(dev_previous_day=np.asarray(previous_day), dev_previous_week=np.asarray(previous_week),
                          dev_four_week_mean=np.asarray(four_week_mean))
    for key, array in arrays.items():
        if array.dtype.kind != "U" and not np.isfinite(array).all():
            raise ValueError(f"Nonfinite prepared array: {state}/{key}")
    for split, n in [("train", 561), ("dev", 141)]:
        for kind, dim in [("numeric", 512), ("calendar", 9), ("metadata", 6), ("y", 48)]:
            if arrays[f"{split}_{kind}"].shape != (n, dim):
                raise ValueError(f"Incorrect prepared shape: {state}/{split}_{kind}")
    return arrays, len(fit_values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="research/2026-09-08-text-evidence/AULF_TEXT_PLAN.json")
    args = parser.parse_args()
    plan_path = absolute(args.plan)
    plan = json.loads(plan_path.read_text())
    if plan["history_days"] != 28 or plan["target_steps"] != 48:
        raise ValueError("Builder implements the frozen 28-day/48-step plan")
    output = absolute(plan["output_root"]) / "prepared"
    output.mkdir(parents=True, exist_ok=False)
    first, last = date(2019, 1, 1), date(2020, 12, 31)
    origins = days_between(date(2019, 1, 29), last)
    if len(origins) != 703:
        raise ValueError("Unexpected complete origin count")
    cut = int(.8 * len(origins))
    train_origins, purge, dev_origins = origins[:cut - 1], origins[cut - 1], origins[cut:]
    required_news_days = {d - timedelta(days=i) for d in train_origins + dev_origins for i in range(1, 8)}
    manifest = {"status": "preparing", "plan": str(plan_path), "output": str(output), "states": plan["states"],
                "target_field": "TOTALDEMAND", "target_steps": 48, "target_frequency": "original 30-minute observations",
                "feature_dimensions": {"numeric": 512, "calendar": 9, "metadata": 6},
                "no_2021_file_opened": True, "future_weather_supplied": False, "models_fitted": False,
                "scores_computed": False, "state_arrays": {},
                "boundaries": {"raw_history_start": first.isoformat(), "numeric_end_inclusive": last.isoformat(),
                               "train_origin_first": train_origins[0].isoformat(), "train_origin_last": train_origins[-1].isoformat(),
                               "train_scaler_end_exclusive": (train_origins[-1] + timedelta(days=1)).isoformat(),
                               "purged_origin": purge.isoformat(), "dev_origin_first": dev_origins[0].isoformat(),
                               "dev_origin_last": dev_origins[-1].isoformat(),
                               "news_date_first": min(required_news_days).isoformat(), "news_date_last": max(required_news_days).isoformat()}}
    try:
        data_root = absolute(plan["data_root"])
        data, weather = read_numeric(data_root / plan["numeric_file"], plan["states"], first, last, last - timedelta(days=1))
        news_json, news, article_count = read_news(data_root / plan["news_file"], required_news_days, train_origins, dev_origins)
        dump(output / "NEWS_DAILY.json", news_json)
        manifest.update(weather_fields=weather, news_file="NEWS_DAILY.json", news_daily_count=len(news_json["daily"]),
                        train_news_days_count=len(news_json["train_news_days"]), parsed_eligible_articles=article_count,
                        news_fields_preserved=["title", "summary", "full_article"],
                        feature_order={"numeric": ["last7day_load_profiles_oldest_first_336", "four_same_weekday_mean_profile48",
                                                    "28day_mean_std_min_max_oldest_first112", "previous_day_weather8", "previous7day_weather8"],
                                       "calendar": ["sin_cos_day_of_year", "sin_cos_weekday", "sin_cos_month", "(year-2019)/2", "Is_Workday", "Is_Aus_Holiday"],
                                       "metadata": ["D-1_count_chars_empty", "D-7_to_D-2_count_chars_empty"]})
        for state in plan["states"]:
            arrays, fit_rows = prepare_state(state, data[state], train_origins, dev_origins, news)
            np.savez_compressed(output / f"{state}.npz", **arrays)
            manifest["state_arrays"][state] = {"file": f"{state}.npz", "train_origins": len(train_origins),
                                               "dev_origins": len(dev_origins), "unique_train_scaler_rows": fit_rows,
                                               "shapes": {k: list(v.shape) for k, v in arrays.items()}}
            print(json.dumps({"state": state, "train": len(train_origins), "dev": len(dev_origins), "status": "written"}), flush=True)
        manifest.update(status="prepared", counts={"train_per_state": 561, "dev_per_state": 141,
                                                   "train_total": 561 * len(plan["states"]), "dev_total": 141 * len(plan["states"]),
                                                   "purged_per_state": 1})
        dump(output / "MANIFEST.json", manifest)
        print(json.dumps({"status": "prepared", "output": str(output), "articles": article_count, **manifest["counts"]}), flush=True)
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        dump(output / "MANIFEST.json", manifest)
        raise


if __name__ == "__main__":
    main()
