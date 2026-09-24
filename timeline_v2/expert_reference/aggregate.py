"""Equal-weight opinions and disagreement; missingness never becomes neutral."""
from __future__ import annotations

from collections import Counter
import copy
from statistics import median

from . import MODELS
from .protocol import missing_opinion


def aggregate_point(opinions: list[dict], *, configured_experts: int = 3) -> dict:
    if configured_experts != 3 or len(opinions) != configured_experts:
        raise ValueError('exactly three configured expert states required')
    scores, directions, expert_scores = [], [], []
    for opinion in opinions:
        status = opinion.get('status')
        if status not in ('valid', 'abstain', 'invalid', 'call_failed', 'not_dispatched'):
            raise ValueError('unknown expert status')
        score = None
        if status == 'valid':
            direction, strength = opinion.get('direction'), opinion.get('strength')
            if (direction not in ('up', 'down', 'neutral') or isinstance(strength, bool) or
                    not isinstance(strength, (int, float)) or
                    strength not in ((0,) if direction == 'neutral' else (.25, .5, .75, 1.))):
                raise ValueError('invalid valid opinion')
            score = strength * (-1 if direction == 'down' else 1)
            scores.append(score); directions.append(direction)
        expert_scores.append(score)
    n = len(scores); counts = Counter(directions); largest = max(counts.values(), default=0)
    center = median(scores) if n else None
    return dict(expert_scores=expert_scores,
                consensus_score=center if n >= 2 and largest > n/2 else None,
                agreement=largest/n if n else None,
                dispersion=sum(abs(x-center) for x in scores)/n if n >= 2 else None,
                coverage=n/configured_experts,
                direction_counts={key: counts[key] for key in ('up', 'down', 'neutral')})


def aggregate_record(case: dict, opinions_by_model: dict) -> dict:
    if set(opinions_by_model) - set(MODELS):
        raise ValueError('unknown expert model')
    opinions = []
    for model in MODELS:
        opinion = opinions_by_model.get(model)
        if opinion is None:
            opinion = missing_opinion(case, status='not_dispatched', reason='not_dispatched')
        expected = dict(record_id=case['record_id'], input_sha256=case['input_sha256'],
                        reference_sha256=case['reference']['reference_sha256'])
        if any(opinion.get(k) != v for k, v in expected.items()):
            raise ValueError('expert opinion identity mismatch')
        if [p['hour'] for p in opinion['points']] != case['request']['forecast_offsets_hours']:
            raise ValueError('expert opinion hours mismatch')
        opinions.append(opinion)
    points = []
    for i, hour in enumerate(case['request']['forecast_offsets_hours']):
        experts = [copy.deepcopy(opinion['points'][i]) for opinion in opinions]
        points.append(dict(hour=hour, **aggregate_point(experts), experts=experts,
                           cited_sources=[p['source_ids'][:] for p in experts]))
    return dict(record_id=case['record_id'], input_sha256=case['input_sha256'],
                reference_sha256=case['reference']['reference_sha256'], model_ids=list(MODELS),
                offered_source_set=[t['source_id'] for t in case['request']['texts']], points=points)
