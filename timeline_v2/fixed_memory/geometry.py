"""Physical-clock contracts. Availability here is a declared dataset proxy."""
from __future__ import annotations

import calendar
import math
from datetime import timedelta
import numpy as np

from scripts.forecast_case_memory import select_candidate_indices
from timeline_v2.fixed_evidence.data import _stamp, _seconds


def pool_key(record):
    family = record['family']
    if family not in ('BTC', 'AULF', 'TimeMMD', 'NHC'):
        raise ValueError('unsupported real-data family')
    return family + ':' + ('cross_storm' if family == 'NHC' else record['entity_id'])


def source_available_at(record):
    # Include even semantically missing source rows: ignoring their content must
    # not move the source clock backwards.
    return max([record['request']['origin']] +
               [s['available_at'] for s in record['request']['texts']], key=_seconds)


def outcome_available_at(record):
    """Conservatively wait until the ENTIRE target grid plus one native interval.

    No target mask/value is inspected. This is intentionally later than the last
    observed label in sparse NHC records, and is not a publication certificate.
    """
    last = max(map(_stamp, record['target_times']))
    sampling = record['history_sampling']
    if sampling['kind'] == 'fixed':
        step = float(sampling['step_hours'])
        if not math.isfinite(step) or step <= 0:
            raise ValueError('invalid native interval')
        last += timedelta(hours=step)
    elif sampling['kind'] in ('calendar', 'calendar_month'):
        step = sampling['step_months']
        if type(step) is not int or step < 1:
            raise ValueError('invalid calendar interval')
        month = last.year * 12 + last.month - 1 + step
        year, month = divmod(month, 12)
        day = (calendar.monthrange(year, month+1)[1] if sampling.get('anchor') == 'month_end'
               else min(last.day, calendar.monthrange(year, month+1)[1]))
        last = last.replace(year=year, month=month+1, day=day)
    else:
        raise ValueError('unknown cadence')
    return last.isoformat().replace('+00:00', 'Z')


def align_curve(hours, values, mask, query_hours):
    """Interpolate inside adjacent supported intervals; never bridge a gap."""
    x, q = np.asarray(hours, np.float64), np.asarray(query_hours, np.float64)
    m = np.asarray(mask)
    y = np.asarray([np.nan if v is None else v for v in values], np.float64)
    if (x.ndim != 1 or not len(x) or y.shape != x.shape or m.shape != x.shape
            or m.dtype != bool or q.ndim != 1 or not np.isfinite(x).all()
            or not np.isfinite(q).all() or np.any(np.diff(x) <= 0)
            or not np.isfinite(y[m]).all()):
        raise ValueError('invalid curve geometry or observed values')
    out, valid = np.zeros(len(q), np.float32), np.zeros(len(q), bool)
    for i, h in enumerate(q):
        j = int(np.searchsorted(x, h))
        if j < len(x) and abs(x[j]-h) < 1e-7:
            if m[j]:
                out[i], valid[i] = y[j], True
        elif 0 < j < len(x) and m[j-1] and m[j]:
            out[i] = y[j-1] + (y[j]-y[j-1])*(h-x[j-1])/(x[j]-x[j-1])
            valid[i] = True
    return out, valid


class DonorIndex:
    def __init__(self, records):
        self.records = records
        self.ids = np.asarray([r['record_id'] for r in records])
        if len(set(self.ids)) != len(self.ids):
            raise ValueError('duplicate records')
        self.origins = np.asarray([_seconds(r['request']['origin']) for r in records])
        self.available = np.asarray([max(_seconds(source_available_at(r)),
                                          _seconds(outcome_available_at(r))) for r in records])
        self.fit = np.asarray([r['split'] == 'FIT' for r in records])
        self.pools = np.asarray([pool_key(r) for r in records])
        self.entities = np.asarray([r['entity_id'] for r in records])

    def select(self, query_index, similarities, top_k):
        q = query_index
        s = np.asarray(similarities, np.float64).copy()
        if s.shape != (len(self.records),):
            raise ValueError('one similarity per indexed row required')
        allowed = self.fit & (self.pools == self.pools[q])
        if self.records[q]['family'] == 'NHC':
            allowed &= self.entities != self.entities[q]
        s[~allowed] = -np.inf
        return select_candidate_indices(s[None], self.origins[q:q+1], self.origins,
            self.available, self.ids[q:q+1], self.ids, top_k, mode='strict')[0]


def candidate_indices(records, query_index, similarities, top_k):
    return DonorIndex(records).select(query_index, similarities, top_k)


def prefix_split(records, fraction=.2):
    if not 0 < fraction < 1:
        raise ValueError('prefix fraction must lie in (0,1)')
    fit = sorted((i for i, r in enumerate(records) if r['split'] == 'FIT'),
                 key=lambda i: (_seconds(records[i]['request']['origin']), records[i]['record_id']))
    if not fit:
        return []
    cutoff = _seconds(records[fit[max(1, math.ceil(len(fit)*fraction))-1]]['request']['origin'])
    return [i for i in fit if _seconds(records[i]['request']['origin']) <= cutoff]
