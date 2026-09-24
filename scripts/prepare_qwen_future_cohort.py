"""Fixed v4 windows with conservative, explicitly uncertified TimeMMD text audit.

No API calls, future numerical values, training, or source writes. Calendar
mentions are evidence for exclusion, never inferred publication timestamps.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import calendar
import copy
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_qwen_full_scoring import OUT, SETTINGS, SNAP, ART, iso, day_time
from scripts.forecast_prompt_search import canonical, digest, file_digest, stamp, write_json
from scripts.qwen_impact_protocol import validate_request

SOURCE = OUT / 'calendar_clean_v4'
DEST = ART / 'qwen_future_impact_20260918/cohort'
EXPECTED = {'BTC': 2000, 'TimeMMD': 4000, 'CAF': 1061, 'AULF': 2805, 'NHC': 4999}
MONTH_NAMES = 'January February March April May June July August September October November December'.split()
MONTH_NUMBERS = {name.lower(): i for i, name in enumerate(MONTH_NAMES, 1)}
MONTH_NUMBERS.update({name[:3].lower(): i for i, name in enumerate(MONTH_NAMES, 1)})
MONTH = '(?:' + '|'.join(sorted(MONTH_NUMBERS, key=len, reverse=True)) + r')\.?'
YEAR = r'(?:19|20)\d{2}'
PROSPECTIVE = re.compile(r'\bmay\s+(?:not\s+)?(?:be|have|rise|fall|increase|decrease|open|close|start|end|occur|reach|affect|lead|cause|continue|peak|improve|reduce|grow|change)\b|\b(?:will|would|shall|might|could)\s+(?:\w+\s+){0,3}\w+|\b(?:expected|projected|forecast|predicted|scheduled|planned|slated|set)\s+(?:to|for)\b|\b(?:plans?|planning|intends?|intending)\s+to\b|\b(?:announced|announces)\b.{0,80}\b(?:plan|proposal|schedule)\b|\b(?:forecast|projection|prediction)\s+(?:for|of)\b', re.I)
REALIZED = re.compile(r'\b(?:was|were|had|has been|have been)\s+(?:\w+\s+){0,2}(?:completed|opened|closed|recorded|realized|achieved|observed|reported|reached|measured)\b|\b(?:experienced|reached|rose|fell|occurred|decreased|increased|totaled|totalled|recorded|observed|achieved|opened|completed)\b', re.I)
ANNUAL = re.compile(r'\b(?:annual (?:total|production|average|summary|output|sales|rainfall)|full[- ]year|entire year|whole year|year[- ]end|year as a whole|total annual|over the (?:whole|entire) year|throughout (?:the year|'+YEAR+r'))\b', re.I)
MONTH_END = re.compile(r'\b(?:towards? the end of (?:the month|'+MONTH+')|by the end of (?:the month|'+MONTH+')|throughout (?:the month|'+MONTH+r')|entire month|whole month|month[- ]end)\b', re.I)
SOURCE_QUARANTINE = {
    'revision': '20260918_scheduled_provenance_v1',
    'classification': 'unresolved_scheduled_event_provenance',
    'proven_retrospective_leakage': False,
    'reason': 'Specific 2024 scheduled-event snippet assigned to a 2002/2007/2008 source interval without historical announcement provenance. Explicit prospective wording does not establish publication availability.',
    'source_ids': [
        'Environment:Environment_search:1159',
        'Environment:Environment_search:1455',
        'Environment:Environment_search:1499',
    ],
    'source_evidence': {'Environment:Environment_search:1159': {'original_text_sha256': '6bbb630d285367eb8aa591d9b5ecc832dd7537fc0e851a4077e423ae14fa29f2', 'original_source_metadata': {'start_date': '2002-04-01', 'end_date': '2002-04-07'}, 'source_row': 1159, 'source_file': 'data/chronomem_sota/timemmd_raw_00281e2d86058286d5548b15a7670e8eda57ef62/time_mmd/textual/Environment/Environment_search.csv'}, 'Environment:Environment_search:1455': {'original_text_sha256': '872593b557ee4da8ff848646e716f2b7e82dbdd6c4bbe016b3598c617606dea2', 'original_source_metadata': {'start_date': '2007-12-03', 'end_date': '2007-12-09'}, 'source_row': 1455, 'source_file': 'data/chronomem_sota/timemmd_raw_00281e2d86058286d5548b15a7670e8eda57ef62/time_mmd/textual/Environment/Environment_search.csv'}, 'Environment:Environment_search:1499': {'original_text_sha256': 'a4c5d4c2dead82ca524483b1b19c3a40ad5d2b55c10345dd923c8def06dcd327', 'original_source_metadata': {'start_date': '2008-10-06', 'end_date': '2008-10-12'}, 'source_row': 1499, 'source_file': 'data/chronomem_sota/timemmd_raw_00281e2d86058286d5548b15a7670e8eda57ef62/time_mmd/textual/Environment/Environment_search.csv'}},
    'policy': 'Skip these exact raw sources at fixed windows; try earlier eligible sources, otherwise retain texts=[]. Do not blanket reject future plans or projections.',
}
LIMITATIONS = [
    'Original historical publication metadata and revision ledger are missing for TimeMMD facts; start_date/end_date are dataset interval proxies.',
    'Regex semantic checks are incomplete and do not certify historical availability or semantic completeness.',
    'Year-only descriptions are not automatically year-end publications; their publication timing remains unresolved.',
    'Past calendar completion does not establish that text was actually published by origin.',
]


def read_jsonl(path):
    """Iterate physical lines; U+2028 inside a JSON string is not a new record."""
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify_sources(sources):
    verified = {}
    for name, expected in sources.items():
        actual = file_digest(Path(name))
        if actual != expected:
            raise ValueError(f'source hash mismatch: {name}; expected {expected}; actual {actual}')
        verified[name] = actual
    return verified


def ensure_new_output(path):
    if Path(path).exists():
        raise FileExistsError(f'output is frozen or already present: {path}; choose a new versioned output')


def local_clause(text, start, end):
    # Date commas are preserved. Coordinating independent clauses do not share
    # forecast permission, even when they are in the same sentence.
    separators = list(re.finditer(r'[;!?\n]|\.(?=\s+[A-Z]|$)|\b(?:but|whereas|while|and)\b|,\s+(?=(?:the|a|an|it|production|demand)\b)', text, re.I))
    left = max([m.end() for m in separators if m.end() <= start] or [0])
    right = min([m.start() for m in separators if m.start() >= end] or [len(text)])
    return text[left:right].strip()


def audit_text_time(text, available_at, origin):
    """Return a conservative exclusion audit without changing source clocks."""
    available, clock = stamp(available_at), stamp(origin)
    reasons = ['dataset_interval_asof_proxy', 'original_publication_metadata_missing', 'semantic_completeness_unverified']
    blocked, mentions, covered = [], [], []
    if available >= clock:
        blocked.append('source_interval_not_before_origin')

    def overlaps(match):
        return any(match.start() < b and a < match.end() for a, b in covered)

    def add(match, start, end, kind, force_completion=False):
        covered.append(match.span())
        clause = local_clause(text, match.start(), match.end())
        prospective = bool(PROSPECTIVE.search(clause))
        prospective_passive = re.compile(r'\b(?:(?:may|will|would|could|might|shall)|(?:expected|scheduled|planned|projected|forecast|predicted)\s+to)\s+(?:not\s+)?(?:be|have been)\s+(?:completed|opened|closed|recorded|realized|achieved|observed|reported|reached|measured)\b', re.I)
        realized = bool(REALIZED.search(prospective_passive.sub(' ', clause)))
        future = start >= clock or (force_completion and end >= clock)
        decision = 'past_or_current_reference_only'
        if future:
            if prospective and not realized:
                decision = 'prospective_local_clause_allowed_with_proxy'
                reasons.append('explicit_prospective_future_reference')
            else:
                decision = 'quarantined_future_realized_or_ambiguous'
                blocked.append('retrospective_future_completion' if realized or force_completion else 'future_reference_without_local_prospect')
        mentions.append(dict(text=match.group(), kind=kind, interval_start=iso(start), interval_end=iso(end),
                             local_clause=clause, explicitly_prospective=prospective, realized_clause=realized,
                             requires_period_completion=force_completion, decision=decision))

    def date(y, m, d):
        return datetime(int(y), int(m), int(d), tzinfo=timezone.utc)

    def day(match, y, m, d, kind='explicit_day'):
        try:
            t = date(y, m, d)
            add(match, t, t, kind)
        except ValueError:
            covered.append(match.span())
            blocked.append('invalid_calendar_date')
            mentions.append(dict(text=match.group(), kind='invalid_calendar_date', decision='quarantined'))

    # Resolve both endpoints together when the year is attached only at the
    # end. These are event dates, never inferred publication timestamps.
    range_pattern = r'\b(' + MONTH + r')\s+(\d{1,2})(?:st|nd|rd|th)?\s*(?:to|through|[-–])\s*(?:(' + MONTH + r')\s+)?(\d{1,2})(?:st|nd|rd|th)?[,]?\s+(' + YEAR + r')\b'
    for m in re.finditer(range_pattern, text, re.I):
        name1, d1, name2, d2, y = m.groups()
        try:
            start = date(y, MONTH_NUMBERS[name1.lower().rstrip('.')], d1)
            end = date(y, MONTH_NUMBERS[(name2 or name1).lower().rstrip('.')], d2)
            if start > end:
                raise ValueError('ambiguous crossyear range')
            add(m, start, end, 'explicit_day_range', True)
        except ValueError:
            covered.append(m.span())
            blocked.append('invalid_or_ambiguous_day_range')
            mentions.append(dict(text=m.group(), kind='ambiguous_day_range', decision='quarantined'))

    for m in re.finditer(r'\b('+YEAR+r')-(\d{2})-(\d{2})\b', text):
        day(m, *m.groups())
    for m in re.finditer(r'\b('+MONTH+r')\s+(\d{1,2})(?:st|nd|rd|th)?[,]?\s+('+YEAR+r')\b', text, re.I):
        if not overlaps(m):
            name, d, y = m.groups(); day(m, y, MONTH_NUMBERS[name.lower().rstrip('.')], d)
    for m in re.finditer(r'\b(\d{1,2})(?:st|nd|rd|th)?\s+('+MONTH+r')\s+('+YEAR+r')\b', text, re.I):
        if not overlaps(m):
            d, name, y = m.groups(); day(m, y, MONTH_NUMBERS[name.lower().rstrip('.')], d)
    # Cross-year winter may be described much later in the sentence, as in the
    # known January 2004 sample. March 1 is a conservative NH winter completion
    # bound, not a fabricated publication day. Geography ambiguity stays logged.
    winter = bool(re.search(r'\bwinter\b', text, re.I))
    for m in re.finditer(r'\b('+YEAR+r')\s*[-–/]\s*('+YEAR+r')\b', text):
        if overlaps(m):
            continue
        y1, y2 = map(int, m.groups())
        if y2 < y1:
            blocked.append('invalid_year_range'); covered.append(m.span()); continue
        add(m, date(y1, 12 if winter else 1, 1), date(y2, 3, 1) if winter else date(y2, 12, 31),
            'winter_crossyear_interval' if winter else 'year_range', force_completion=True)
        if winter:
            reasons.append('winter_northern_hemisphere_calendar_proxy_not_publication')
    for m in re.finditer(r'\b(winter|spring|summer|autumn|fall)\s+(?:of\s+)?('+YEAR+r')\b', text, re.I):
        if overlaps(m):
            continue
        season, y = m.group(1).lower(), int(m.group(2))
        a, b = {'spring': (3, 6), 'summer': (6, 9), 'autumn': (9, 12), 'fall': (9, 12), 'winter': (12, 3)}[season]
        add(m, date(y, a, 1), date(y + (season == 'winter'), b, 1), 'season_interval', True)
        reasons.append('season_geography_and_naming_proxy_unresolved')
    for m in re.finditer(r'\b('+MONTH+r')\s+('+YEAR+r')\b', text, re.I):
        if overlaps(m):
            continue
        name, y = m.groups(); month = MONTH_NUMBERS[name.lower().rstrip('.')]
        as_of = bool(re.search(r'\bas of\s*$', text[max(0, m.start()-12):m.start()], re.I))
        clause = local_clause(text, m.start(), m.end())
        as_of = as_of and not MONTH_END.search(clause) and not ANNUAL.search(clause)
        add(m, date(y, month, 1), date(y, month, calendar.monthrange(int(y), month)[1]), 'as_of_month_reference' if as_of else 'month_interval', not as_of)
        if as_of:
            reasons.append('as_of_month_publication_proxy_unresolved')
    for m in re.finditer(r'\b('+YEAR+r')-(\d{2})\b', text):
        if not overlaps(m):
            y, month = map(int, m.groups())
            try:
                add(m, date(y, month, 1), date(y, month, calendar.monthrange(y, month)[1]), 'month_interval', True)
            except ValueError:
                blocked.append('invalid_calendar_date'); covered.append(m.span())
    for m in re.finditer(r'\b('+MONTH+r')\s+(\d{1,2})(?:st|nd|rd|th)?\b', text, re.I):
        if not overlaps(m):
            name, d = m.groups(); day(m, available.year, MONTH_NUMBERS[name.lower().rstrip('.')], d, 'day_in_source_interval_year')
            reasons.append('yearless_day_anchored_to_original_interval_year_unresolved')
    for m in MONTH_END.finditer(text):
        # Prefer explicitly stated month/year intervals, otherwise source month.
        months = [v for v in mentions if v['kind'] == 'month_interval']
        if months:
            continue
        named_month = re.search(r'\b(' + MONTH + r')\b', m.group(), re.I)
        month = MONTH_NUMBERS[named_month.group().lower().rstrip('.')] if named_month else available.month
        add(m, date(available.year, month, 1), date(available.year, month, calendar.monthrange(available.year, month)[1]), 'named_month_completion' if named_month else 'relative_source_month_completion', True)
        reasons.append('relative_month_anchored_to_original_interval_unresolved')
    for m in re.finditer(r'\b'+YEAR+r'\b', text):
        if overlaps(m):
            continue
        y = int(m.group()); clause = local_clause(text, m.start(), m.end())
        annual = bool(ANNUAL.search(clause))
        add(m, date(y, 1, 1), date(y, 12, 31), 'annual_summary' if annual else 'year_only_reference', annual)
        if not annual:
            reasons.append('year_only_publication_proxy_unresolved')
    return dict(eligible=not blocked, reasons=list(dict.fromkeys(reasons + blocked)), temporal_mentions=mentions,
                available_at=available_at, origin=origin, availability_basis='dataset_interval_asof_proxy',
                availability_certified=False, semantic_completeness_certified=False,
                publication_timestamp_inferred=False)


def select_text(docs, origin, lookback_days):
    clock = stamp(origin)
    candidates = [d for d in docs if timedelta(0) < clock - stamp(d['available_at']) <= timedelta(days=lookback_days)]
    rejected = []
    for doc in reversed(sorted(candidates, key=lambda d: (d['available_at'], d['issued_at'], d['source_id']))):
        audit = audit_text_time(doc['text'], doc['available_at'], origin)
        if doc['source_id'] in SOURCE_QUARANTINE['source_ids']:
            audit['eligible'] = False
            audit['reasons'].append(SOURCE_QUARANTINE['classification'])
            audit['source_provenance_quarantine'] = {k: copy.deepcopy(v) for k, v in SOURCE_QUARANTINE.items() if k not in ('source_ids', 'source_evidence')}
            audit['source_provenance_quarantine']['bound_source_evidence'] = copy.deepcopy(SOURCE_QUARANTINE['source_evidence'][doc['source_id']])
        if audit['eligible']:
            return doc, dict(selected_audit=audit, rejected_candidates=rejected, no_text_reason=None,
                             candidates_in_lookback=len(candidates))
        rejected.append(dict(source_id=doc['source_id'], available_at=doc['available_at'], text=doc['text'], audit=audit))
    return None, dict(selected_audit=None, rejected_candidates=rejected, candidates_in_lookback=len(candidates),
                      no_text_reason='all_in_lookback_candidates_quarantined' if candidates else 'no_raw_fact_in_original_lookback')


def validate_quarantine_evidence(doc):
    expected = SOURCE_QUARANTINE['source_evidence'].get(doc['source_id'])
    if expected and (digest(doc['text']) != expected['original_text_sha256'] or
                     doc['original_source_metadata'] != expected['original_source_metadata']):
        raise ValueError('quarantined source evidence changed: ' + doc['source_id'])


def load_raw_facts(domain, boundary):
    docs, files, dropped = [], {}, Counter()
    for path in sorted((SNAP / 'textual' / domain).glob('*.csv')):
        files[str(path)] = file_digest(path)
        with path.open(encoding='utf-8') as handle:
            for i, record in enumerate(csv.DictReader(handle)):
                body = record.get('fact', '').strip()
                if body.lower() in ('', 'na', 'nan'):
                    dropped['empty_fact'] += 1; continue
                try:
                    start, end = day_time(record['start_date']), day_time(record['end_date'])
                except (ValueError, TypeError):
                    dropped['invalid_interval'] += 1; continue
                if start > end or end >= stamp(boundary):
                    dropped['invalid_or_outside_train_interval'] += 1; continue
                docs.append(dict(source_id=f'{domain}:{path.stem}:{i}', issued_at=iso(start), available_at=iso(end), text=body,
                                 source_file=str(path), source_row=i, original_text_sha256=digest(body),
                                 original_source_metadata={'start_date': record['start_date'], 'end_date': record['end_date']},
                                 availability_basis='dataset_interval_asof_proxy', availability_certified=False,
                                 original_publication_metadata_available=False))
    for doc in docs:
        validate_quarantine_evidence(doc)
    if not docs:
        raise ValueError(f'no parseable TRAIN raw facts for {domain}; investigate source dates before exporting')
    return docs, files, dict(dropped)


def horizon_metadata(row, family, domain, train_boundary=None):
    offsets = row['forecast_offsets_hours']
    times = [stamp(h['time']) for h in row['history']]
    deltas = sorted(set((b-a).total_seconds()/3600 for a, b in zip(times, times[1:])))
    if family in ('TimeMMD', 'BTC'):
        cadence = {'M': 'monthly', 'W': 'weekly', 'D': 'daily'}[SETTINGS[domain][0]]
    elif family == 'CAF':
        cadence = {'m4_monthly': 'monthly', 'm4_weekly': 'weekly', 'mexico_city_bikes': 'hourly'}[domain]
    else:
        cadence = {'AULF': 'half_hourly', 'NHC': 'three_hourly'}[family]
    targets = [stamp(row['origin']) + timedelta(hours=float(h)) for h in offsets]
    if train_boundary and any(t > stamp(train_boundary) for t in targets):
        raise ValueError('native target outside original TRAIN boundary: ' + row['record_id'])
    resolution = cadence not in ('monthly', 'weekly')
    return dict(record_id=row['record_id'], family=family, domain=domain, history_cadence_hours=deltas,
                native_cadence=cadence, native_offsets_hours=offsets, native_target_timestamps=[iso(t) for t in targets],
                requested_calendar_hours=[120, 360, 720], observed_day_level_target_available=resolution,
                observed_day_level_target_available_meaning='resolution flag only; no future labels read',
                train_boundary=train_boundary, train_boundary_source='original source audit' if train_boundary else 'original fit membership; no global calendar boundary supplied',
                calendar_horizons=[dict(hours=h, on_native_grid=h in offsets,
                                       inside_native_target_span=min(offsets) <= h <= max(offsets),
                                       observed_day_level_target_available=resolution,
                                       usable_as_exact_native_label=h in offsets) for h in [120, 360, 720]],
                future_values_read=False)


def write_jsonl(path, rows):
    with Path(path).open('x', encoding='utf-8') as handle:
        for row in rows:
            handle.write(canonical(row) + '\n')


def build(output=DEST):
    output = Path(output)
    ensure_new_output(output)
    csv.field_size_limit(10**7)
    manifest_path = SOURCE / 'REQUEST_COHORT.json'
    inherited = json.loads(manifest_path.read_text())
    inherited_sources = verify_sources(inherited['source_files'])
    dependencies = {str(manifest_path): file_digest(manifest_path)}
    for name, metadata in inherited['outputs'].items():
        path = SOURCE / name
        verify_sources({str(path): metadata['sha256']})
        dependencies[str(path)] = metadata['sha256']
    join_path = SOURCE / 'JOIN_MAP.json'
    verify_sources({str(join_path): inherited['join_map_sha256']})
    dependencies[str(join_path)] = inherited['join_map_sha256']
    joins = json.loads(join_path.read_text())
    join_lookup = {j['record_id']: j for j in joins}
    original_groups = {family: read_jsonl(SOURCE / f'{family}_REQUESTS.jsonl') for family in EXPECTED}
    groups = copy.deepcopy(original_groups)
    all_original = read_jsonl(SOURCE / 'ALL_REQUESTS.jsonl')
    raw, raw_counts = {}, {}
    for domain in inherited['timemmd_domain_counts']:
        boundary = inherited['source_audits'][domain]['train_boundary']
        raw[domain], paths, raw_counts[domain] = load_raw_facts(domain, boundary)
        dependencies.update(paths)
    source_counts = Counter({k: 0 for k in ('changed', 'unchanged', 'no_text', 'restored', 'dropped_old_source_assignments')})
    by_domain, audits, changed_inputs = defaultdict(Counter), [], []
    samples = defaultdict(list)
    for row, previous in zip(groups['TimeMMD'], original_groups['TimeMMD']):
        join = join_lookup[row['record_id']]
        domain = join['domain']
        selected, selection = select_text(raw[domain], row['origin'], SETTINGS[domain][3])
        row['texts'] = [] if selected is None else [{k: selected[k] for k in ('source_id', 'issued_at', 'available_at', 'text')}]
        # Keep original request schema/source-kind byte for byte. Proxy semantics
        # and missing publication metadata are recorded in the sidecar, never
        # promoted to a certified source kind.
        before, after = digest(previous), digest(row)
        if join['input_sha256'] != before:
            raise ValueError('inherited join input mismatch: ' + row['record_id'])
        category = 'no_text' if not row['texts'] else 'unchanged' if before == after else 'changed'
        restored = bool(selected and any(s['source_id'] == selected['source_id'] and s['available_at'] != selected['available_at'] for s in previous['texts']))
        # Restoration also covers a raw fact excluded by the old bare-year floor.
        if selected:
            from scripts.prepare_qwen_calendar_clean_scoring import fact_calendar_floor
            old_floor, _ = fact_calendar_floor(selected['text'], selected['available_at'])
            restored = restored or old_floor >= stamp(row['origin'])
        source_counts[category] += 1; by_domain[domain][category] += 1
        source_counts['restored'] += restored; by_domain[domain]['restored'] += restored
        old_ids = {t['source_id'] for t in previous['texts']}
        new_ids = {t['source_id'] for t in row['texts']}
        dropped = len(old_ids - new_ids)
        source_counts['dropped_old_source_assignments'] += dropped
        by_domain[domain]['dropped_old_source_assignments'] += dropped
        entry = dict(record_id=row['record_id'], domain=domain, origin=row['origin'], category=category, restored=restored,
                     before_input_sha256=before, after_input_sha256=after,
                     old_source_ids=sorted(old_ids), selected_source_id=selected['source_id'] if selected else None,
                     source_availability_provenance=selected, **selection)
        audits.append(entry)
        if len(samples[category]) < 12:
            samples[category].append(entry)
        if restored and len(samples['restored']) < 12:
            samples['restored'].append(entry)
        if before != after:
            changed_inputs.append(dict(record_id=row['record_id'], previous_input_sha256=before, input_sha256=after))
        join['input_sha256'] = after
        join['sources'] = [selected] if selected else []
        join['time_audit'] = dict(availability_certified=False, availability_basis='dataset_interval_asof_proxy',
                                  no_text_reason=selection['no_text_reason'], source_dates_unchanged=True)
        if {k: v for k, v in row.items() if k != 'texts'} != {k: v for k, v in previous.items() if k != 'texts'}:
            raise AssertionError('numerical request changed')
    lookup = {r['record_id']: r for rows in groups.values() for r in rows}
    all_rows = [lookup[r['record_id']] for r in all_original]
    if len(all_rows) != 14865 or len(lookup) != 14865:
        raise ValueError('fixed cohort identity mismatch')
    horizons = []
    # Assert immutable original TRAIN membership before adding metadata. Numeric
    # arrays are not opened; offsets/timestamps alone describe the native grid.
    aulf_manifest = ART / 'aulf_text_screen_20260908/prepared/MANIFEST.json'
    aulf_boundary = json.loads(aulf_manifest.read_text())['boundaries']['train_scaler_end_exclusive']
    caf_records = {}
    for family, rows in groups.items():
        if len(rows) != EXPECTED[family]:
            raise ValueError('family count changed')
        for row in rows:
            validate_request(row)
            join = join_lookup[row['record_id']]
            domain = join['domain']
            boundary = inherited['source_audits'].get(domain, {}).get('train_boundary')
            if family == 'AULF':
                boundary = iso(day_time(aulf_boundary))
            if family == 'NHC':
                # Explicit archived train split ends in 2018; every target must
                # remain inside those years, not just the origin.
                boundary = '2019-01-01T00:00:00Z'
            item = horizon_metadata(row, family, domain, boundary)
            if family == 'NHC':
                item['train_boundary_source'] = 'archived NHC TRAIN year rule through 2018 from inherited builder; original audit has no separate calendar boundary'
            elif family == 'AULF':
                item['train_boundary_source'] = str(aulf_manifest) + ': boundaries.train_scaler_end_exclusive'
            if 'native_target_period_ends' in join and item['native_target_timestamps'] != join['native_target_period_ends']:
                raise ValueError('original native target timestamps changed')
            if family == 'CAF':
                p = join['source_text_file']
                if p not in caf_records:
                    caf_records[p] = {r['entity_id']: r for r in json.loads(Path(p).read_text())}
                original = caf_records[p][row['record_id']]['source_metadata']['future_timestamp'][:len(row['forecast_offsets_hours'])]
                if [day_time(t) for t in original] != [stamp(t) for t in item['native_target_timestamps']]:
                    raise ValueError('CAF original fit native target grid mismatch')
                item['train_membership_evidence'] = dict(source_text_file=p, role='original fit', exact_native_timestamps_verified=True)
            item['all_native_target_timestamps_in_train'] = True
            horizons.append(item)
    for path in (Path(__file__), ROOT / 'tests/test_qwen_future_cohort.py', ROOT / 'scripts/prepare_qwen_calendar_clean_scoring.py', ROOT / 'scripts/forecast_prompt_search.py', ROOT / 'scripts/doublecast_all_domain_quick.py'):
        dependencies[str(path)] = file_digest(path)
    # Recheck after all reads so changed inputs cannot receive a frozen receipt.
    verify_sources(inherited_sources)
    verify_sources(dependencies)
    output.mkdir(parents=True, exist_ok=False)
    outputs = {}
    for family, rows in [*groups.items(), ('ALL', all_rows)]:
        path = output / f'{family}_REQUESTS.jsonl'
        if family not in ('TimeMMD', 'ALL'):
            shutil.copyfile(SOURCE / path.name, path)
        else:
            write_jsonl(path, rows)
        outputs[path.name] = dict(rows=len(rows), sha256=file_digest(path))
        if family not in ('TimeMMD', 'ALL') and file_digest(path) != inherited['outputs'][path.name]['sha256']:
            raise AssertionError('other family bytes changed')
    write_json(output / 'JOIN_MAP.json', joins)
    write_jsonl(output / 'HORIZON_METADATA.jsonl', horizons)
    write_json(output / 'TIME_AUDIT.json', dict(status='semantic_exclusion_only_not_certified', counts=dict(source_counts),
        count_definitions={'changed': 'nonempty input hash differs from calendar_clean_v4', 'unchanged': 'input hash identical',
                           'no_text': 'fixed numerical window retained with empty texts', 'restored': 'nonexclusive: source timestamp restored or old calendar floor would exclude source',
                           'dropped_old_source_assignments': 'old source IDs not selected at their original fixed window'},
        by_domain={k: dict(v) for k, v in by_domain.items()}, raw_fact_filter_counts=raw_counts,
        availability_certified=False, semantic_completeness_certified=False, limitations=LIMITATIONS,
        fallback_cohort=str(SOURCE), fallback_modified=False, samples=dict(samples), windows=audits, changed_inputs=changed_inputs))
    write_json(output / 'SOURCE_INTEGRITY.json', dict(status='all_inherited_and_new_dependency_hashes_verified',
        inherited_source_files=inherited_sources, new_dependencies=dependencies, original_dataset_files_modified=False,
        future_numeric_arrays_opened=False, checks_before_and_after_reads=True))
    write_json(output / 'SOURCE_QUARANTINE.json', SOURCE_QUARANTINE)
    for name in ('HORIZON_METADATA.jsonl', 'TIME_AUDIT.json', 'SOURCE_INTEGRITY.json', 'SOURCE_QUARANTINE.json'):
        outputs[name] = dict(sha256=file_digest(output / name))
    manifest = {k: copy.deepcopy(v) for k, v in inherited.items() if k not in ('prompt_file', 'prompt_sha256', 'outputs', 'source_files', 'join_map_sha256', 'status')}
    manifest.update(status='prepared_semantic_proxy_cohort_no_provider_calls', rows=len(all_rows), by_family=EXPECTED,
        fixed_windows_source=str(manifest_path), fallback_cohort=str(SOURCE), source_files={**inherited_sources, **dependencies},
        outputs=outputs, join_map_sha256=file_digest(output / 'JOIN_MAP.json'), text_revision_counts=dict(source_counts),
        prompt_binding='unbound; no old prompt hash copied', future_values_read=False, training_started=False,
        availability_certified=False, semantic_completeness_certified=False,
        availability_limits=[*[v for v in inherited['availability_limits'] if 'calendar guard delays' not in v], *LIMITATIONS],
        inherited_historical_availability_limits=inherited['availability_limits'],
        semantic_revision='v3_scheduled_source_provenance',
        source_quarantine_revision=SOURCE_QUARANTINE['revision'],
        calendar_policy='Reject explicit future realized or ambiguous mentions; permit only local prospective clauses. Keep original dataset interval timestamps. Bare years are unresolved proxies, not automatic year-end dates.')
    write_json(output / 'REQUEST_COHORT.json', manifest)
    return dict(output=str(output), rows=len(all_rows), by_family=EXPECTED, counts=dict(source_counts),
                inherited_source_hashes_verified=len(inherited_sources), new_dependencies_verified=len(dependencies))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST)
    args = parser.parse_args()
    print(canonical(build(args.output)))


if __name__ == '__main__':
    main()
