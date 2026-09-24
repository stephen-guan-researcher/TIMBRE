"""Parsers for archived NHC discussions and Atlantic HURDAT2."""

from __future__ import annotations

import csv
import html
import io
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Iterable


class NHCParseError(ValueError):
    """Raised when an official NHC product violates the expected schema."""


class NoNumericForecastError(NHCParseError):
    """Raised for a valid terminal product with no numeric intensity baseline."""


@dataclass(frozen=True)
class ForecastPoint:
    horizon_hours: int
    valid_time: datetime
    latitude: float
    longitude: float
    max_wind_kt: int


@dataclass(frozen=True)
class DiscussionRecord:
    storm_id: str
    advisory_number: int
    issue_time: datetime
    title: str
    narrative: str
    forecast_points: tuple[ForecastPoint, ...]
    forecaster: str


@dataclass(frozen=True)
class BestTrackPoint:
    storm_id: str
    valid_time: datetime
    status: str
    latitude: float
    longitude: float
    max_wind_kt: int | None
    min_pressure_mb: int | None


class _PreExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "pre":
            self._depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "pre" and self._depth:
            self._depth -= 1

    def handle_data(self, data: str) -> None:
        if self._depth:
            self._chunks.append(data)

    @property
    def text(self) -> str:
        return "".join(self._chunks)


_STORM_ID_RE = re.compile(r"\b(?:AL|EP|CP)\d{6}\b")
_TITLE_RE = re.compile(
    r"(?im)^(?P<title>.+?\bDiscussion)\s+Number\s+(?P<number>\d+)"
    r"(?:\s+CORRECTED|\s*\.{3}[^\r\n]*)?\s*$"
)
_ISSUE_RE = re.compile(
    r"(?im)^(?:(?P<hhmm>\d{1,4})\s+(?P<ampm>AM|PM)|"
    r"(?P<special_clock>NOON|MIDNIGHT))\s+"
    r"(?P<zone>[A-Z]{2,4})\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+"
    r"(?P<month>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+"
    r"(?P<day>\d{1,2})\s+(?P<year>\d{4})\s*$"
)
_FORECAST_MARKER_RE = re.compile(
    r"(?im)^\s*FORECAST POSITIONS AND MAX WINDS\s*$"
)
_FORECAST_LINE_RE = re.compile(
    r"(?im)^\s*(?P<label>INIT(?:IAL)?|\d{1,3}(?:H|HR(?:\s+VT)?))\s+"
    r"(?P<day>\d{2})/(?P<hhmm>\d{4})Z\s+"
    r"(?P<lat>\d{1,2}(?:\.\d+)?)(?P<lat_hemi>[NS])\s+"
    r"(?P<lon>\d{1,3}(?:\.\d+)?)(?P<lon_hemi>[EW])\s+"
    r"(?P<wind>\d{1,3})\s+KTS?\b"
)
_FORECASTER_RE = re.compile(r"(?im)^\s*Forecaster\s+(?P<name>[^\r\n]+?)\s*$")
_LEGACY_SIGNATURE_RE = re.compile(
    r"^[A-Z][A-Z'-]{2,}(?:/[A-Z][A-Z'-]{2,})*$"
)
_KEY_MESSAGES_RE = re.compile(r"(?im)^\s*Key Messages\s*:\s*$")
_MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}
_ZONE_OFFSETS = {
    "UTC": 0,
    "GMT": 0,
    "CVT": -1,
    "AST": -4,
    "EDT": -4,
    "EST": -5,
    "CDT": -5,
    "CST": -6,
    "MDT": -6,
    "MST": -7,
    "PDT": -7,
    "PST": -8,
    "HST": -10,
}
_INTENT_PHRASES = (
    "official forecast",
    "nhc forecast",
    "forecast calls",
    "forecast shows",
    "intensity forecast",
    "track forecast",
    "forecast lies",
    "expected to",
    "is forecast to",
    "will become",
    "should become",
)


def extract_product_text(raw: bytes) -> str:
    """Return the NHC product from either plain text or an archived HTML page."""

    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise NHCParseError("NHC product is not valid UTF-8") from error
    decoded = decoded.replace("\r\n", "\n").replace("\r", "\n")
    if re.search(r"<\s*(?:html|pre)\b", decoded, flags=re.IGNORECASE):
        parser = _PreExtractor()
        parser.feed(decoded)
        if not parser.text.strip():
            raise NHCParseError("archived HTML contains no preformatted product")
        decoded = html.unescape(parser.text)
    return decoded.strip()


def parse_discussion(
    raw: bytes,
    *,
    expected_storm_id: str | None = None,
    expected_advisory_number: int | None = None,
) -> DiscussionRecord:
    text = extract_product_text(raw)
    storm_match = _STORM_ID_RE.search(text)
    title_match = _TITLE_RE.search(text)
    issue_match = _ISSUE_RE.search(text)
    table_match = _FORECAST_MARKER_RE.search(text)
    first_forecast_match = _FORECAST_LINE_RE.search(text)
    forecaster_match = _FORECASTER_RE.search(text)
    if expected_storm_id is not None and not _STORM_ID_RE.fullmatch(expected_storm_id):
        raise ValueError(f"invalid expected storm id: {expected_storm_id!r}")
    if expected_advisory_number is not None and expected_advisory_number < 1:
        raise ValueError("expected advisory number must be positive")
    if not storm_match and expected_storm_id is None:
        raise NHCParseError("discussion is missing a storm id")
    if not title_match:
        raise NHCParseError("discussion is missing its advisory number")
    if not issue_match:
        raise NHCParseError("discussion is missing a supported issue timestamp")
    if not table_match and not first_forecast_match:
        raise NHCParseError("discussion is missing its forecast table")
    table_start = (
        table_match.start() if table_match is not None else first_forecast_match.start()
    )
    forecast_start = (
        table_match.end() if table_match is not None else first_forecast_match.start()
    )
    if table_start <= issue_match.end():
        raise NHCParseError("forecast table precedes the narrative")

    body_storm_id = storm_match.group(0) if storm_match else None
    if expected_storm_id is not None and body_storm_id not in {None, expected_storm_id}:
        raise NHCParseError(
            f"storm identity mismatch: expected {expected_storm_id}, found {body_storm_id}"
        )
    advisory_number = int(title_match.group("number"))
    if (
        expected_advisory_number is not None
        and advisory_number != expected_advisory_number
    ):
        raise NHCParseError(
            "advisory identity mismatch: "
            f"expected {expected_advisory_number}, found {advisory_number}"
        )

    issue_time = _parse_issue_time(issue_match)
    narrative = text[issue_match.end() : table_start].strip()
    narrative, narrative_forecaster = _remove_forecaster_signature(narrative)
    if not narrative:
        raise NHCParseError("discussion narrative is empty")

    points: list[ForecastPoint] = []
    horizons: set[int] = set()
    for match in _FORECAST_LINE_RE.finditer(text[forecast_start:]):
        label = re.sub(r"\s+", "", match.group("label").upper())
        horizon = 0 if label.startswith("INIT") else int(re.match(r"\d+", label).group(0))
        if horizon in horizons:
            raise NHCParseError(f"duplicate forecast horizon: {horizon}")
        horizons.add(horizon)
        valid_time = _infer_table_timestamp(
            issue_time=issue_time,
            day=int(match.group("day")),
            hhmm=match.group("hhmm"),
            horizon_hours=horizon,
        )
        latitude = _signed_coordinate(match.group("lat"), match.group("lat_hemi"))
        longitude = _signed_coordinate(match.group("lon"), match.group("lon_hemi"))
        wind = int(match.group("wind"))
        if not 0 <= wind <= 250:
            raise NHCParseError(f"impossible forecast wind: {wind}")
        points.append(
            ForecastPoint(
                horizon_hours=horizon,
                valid_time=valid_time,
                latitude=latitude,
                longitude=longitude,
                max_wind_kt=wind,
            )
        )
    if not points or points[0].horizon_hours != 0:
        raise NoNumericForecastError("forecast table has no numeric INIT row")
    if any(left.horizon_hours >= right.horizon_hours for left, right in zip(points, points[1:])):
        raise NHCParseError("forecast horizons are not strictly increasing")

    return DiscussionRecord(
        storm_id=body_storm_id or expected_storm_id or "",
        advisory_number=advisory_number,
        issue_time=issue_time,
        title=title_match.group("title").strip(),
        narrative=narrative,
        forecast_points=tuple(points),
        forecaster=(
            forecaster_match.group("name").strip()
            if forecaster_match
            else narrative_forecaster
        ),
    )


def sanitize_rationale(text: str, view: str = "full") -> str:
    """Create a digit-free rationale view without forecast-table leakage."""

    if view not in {"full", "environment_only", "forecast_intent_only"}:
        raise ValueError(f"unknown rationale view: {view}")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _FORECAST_MARKER_RE.split(normalized, maxsplit=1)[0]
    issue_match = _ISSUE_RE.search(normalized)
    if issue_match:
        normalized = normalized[issue_match.end() :]
    normalized = _KEY_MESSAGES_RE.split(normalized, maxsplit=1)[0]
    normalized = re.sub(r"(?im)^\s*(?:ZCZC|NNNN|\$\$|Forecaster\b).*$", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()]
    if view == "environment_only":
        sentences = [sentence for sentence in sentences if not _is_forecast_intent(sentence)]
    elif view == "forecast_intent_only":
        sentences = [sentence for sentence in sentences if _is_forecast_intent(sentence)]
    selected = " ".join(sentences)
    selected = re.sub(r"\S*\d\S*", "<NUM>", selected)
    selected = re.sub(r"(?:<NUM>\s*){2,}", "<NUM> ", selected)
    return re.sub(r"\s+", " ", selected).strip()


def parse_hurdat2(raw: bytes) -> dict[tuple[str, datetime], BestTrackPoint]:
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise NHCParseError("HURDAT2 is not valid UTF-8") from error
    rows = list(csv.reader(io.StringIO(decoded)))
    result: dict[tuple[str, datetime], BestTrackPoint] = {}
    index = 0
    while index < len(rows):
        row = rows[index]
        if not row or not any(cell.strip() for cell in row):
            index += 1
            continue
        storm_id = row[0].strip()
        if not re.fullmatch(r"(?:AL|EP|CP)\d{6}", storm_id):
            raise NHCParseError(f"invalid HURDAT2 storm header: {storm_id!r}")
        if len(row) < 3:
            raise NHCParseError(f"incomplete HURDAT2 header for {storm_id}")
        try:
            declared_count = int(row[2].strip())
        except ValueError as error:
            raise NHCParseError(f"invalid HURDAT2 row count for {storm_id}") from error
        data_rows = rows[index + 1 : index + 1 + declared_count]
        if len(data_rows) != declared_count or any(
            candidate and re.fullmatch(r"(?:AL|EP|CP)\d{6}", candidate[0].strip())
            for candidate in data_rows
        ):
            raise NHCParseError(f"{storm_id} declares {declared_count} rows but the file ends early")
        for data_row in data_rows:
            point = _parse_hurdat_point(storm_id, data_row)
            key = (storm_id, point.valid_time)
            if key in result:
                raise NHCParseError(f"duplicate HURDAT2 timestamp for {storm_id}: {point.valid_time}")
            result[key] = point
        index += declared_count + 1
    return result


def _parse_issue_time(match: re.Match[str]) -> datetime:
    zone_name = match.group("zone").upper()
    if zone_name not in _ZONE_OFFSETS:
        raise NHCParseError(f"unsupported issue timezone: {zone_name}")
    special_clock = match.group("special_clock")
    if special_clock is not None:
        hour = 12 if special_clock.upper() == "NOON" else 0
        minute = 0
    else:
        clock = match.group("hhmm")
        if len(clock) <= 2:
            hour = int(clock)
            minute = 0
        else:
            hhmm = clock.zfill(4)
            hour = int(hhmm[:2])
            minute = int(hhmm[2:])
        if not 1 <= hour <= 12 or not 0 <= minute <= 59:
            raise NHCParseError(f"invalid local issue time: {clock}")
        if match.group("ampm").upper() == "AM":
            hour = 0 if hour == 12 else hour
        else:
            hour = hour if hour == 12 else hour + 12
    local_zone = timezone(timedelta(hours=_ZONE_OFFSETS[zone_name]))
    local = datetime(
        int(match.group("year")),
        _MONTHS[match.group("month").title()],
        int(match.group("day")),
        hour,
        minute,
        tzinfo=local_zone,
    )
    return local.astimezone(timezone.utc)


def _remove_forecaster_signature(narrative: str) -> tuple[str, str]:
    explicit = _FORECASTER_RE.search(narrative)
    if explicit:
        cleaned = _FORECASTER_RE.sub("", narrative)
        return cleaned.strip(), explicit.group("name").strip()
    lines = narrative.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        candidate = lines[index].strip()
        if not candidate:
            continue
        if _LEGACY_SIGNATURE_RE.fullmatch(candidate):
            del lines[index]
            return "\n".join(lines).strip(), candidate
        break
    return narrative, ""


def _infer_table_timestamp(
    *, issue_time: datetime, day: int, hhmm: str, horizon_hours: int
) -> datetime:
    hour = int(hhmm[:2])
    minute = int(hhmm[2:])
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise NHCParseError(f"invalid forecast-table time: {hhmm}")
    candidates: list[datetime] = []
    for month_delta in (-1, 0, 1, 2):
        year, month = _shift_month(issue_time.year, issue_time.month, month_delta)
        try:
            candidates.append(datetime(year, month, day, hour, minute, tzinfo=timezone.utc))
        except ValueError:
            continue
    if not candidates:
        raise NHCParseError(f"invalid forecast-table day: {day}")
    expected_delta = 0 if horizon_hours == 0 else max(0, horizon_hours - 3)
    expected = issue_time + timedelta(hours=expected_delta)
    chosen = min(candidates, key=lambda candidate: abs(candidate - expected))
    if abs(chosen - expected) > timedelta(hours=36):
        raise NHCParseError(
            f"forecast-table timestamp {chosen.isoformat()} is inconsistent with horizon {horizon_hours}"
        )
    return chosen


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    ordinal = year * 12 + (month - 1) + delta
    return ordinal // 12, ordinal % 12 + 1


def _signed_coordinate(value: str, hemisphere: str) -> float:
    coordinate = float(value)
    if hemisphere.upper() in {"S", "W"}:
        coordinate = -coordinate
    return coordinate


def _is_forecast_intent(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(phrase in lowered for phrase in _INTENT_PHRASES)


def _parse_hurdat_point(storm_id: str, row: Iterable[str]) -> BestTrackPoint:
    fields = [field.strip() for field in row]
    if len(fields) < 8:
        raise NHCParseError(f"incomplete HURDAT2 row for {storm_id}")
    try:
        valid_time = datetime.strptime(fields[0] + fields[1], "%Y%m%d%H%M").replace(
            tzinfo=timezone.utc
        )
        latitude = _parse_hurdat_coordinate(fields[4], positive="N", negative="S")
        longitude = _parse_hurdat_coordinate(fields[5], positive="E", negative="W")
        max_wind = int(fields[6])
        pressure_value = int(fields[7])
    except (ValueError, IndexError) as error:
        raise NHCParseError(f"invalid HURDAT2 row for {storm_id}: {fields[:8]!r}") from error
    if max_wind != -99 and not 0 <= max_wind <= 250:
        raise NHCParseError(f"impossible HURDAT2 wind for {storm_id}: {max_wind}")
    return BestTrackPoint(
        storm_id=storm_id,
        valid_time=valid_time,
        status=fields[3],
        latitude=latitude,
        longitude=longitude,
        max_wind_kt=None if max_wind == -99 else max_wind,
        min_pressure_mb=None if pressure_value < 0 else pressure_value,
    )


def _parse_hurdat_coordinate(value: str, *, positive: str, negative: str) -> float:
    match = re.fullmatch(r"(\d{1,3}(?:\.\d+)?)([NSEW])", value)
    if not match or match.group(2) not in {positive, negative}:
        raise ValueError(f"invalid coordinate: {value}")
    coordinate = float(match.group(1))
    return coordinate if match.group(2) == positive else -coordinate
