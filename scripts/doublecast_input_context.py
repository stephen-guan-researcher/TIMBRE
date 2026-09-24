"""Pure, outcome-isolated context construction for native DoubleCast input."""
from datetime import datetime
import math


def _time(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Strict availability needs an explicit timezone')
    return parsed


def select_cases(query_id, query_origin, candidates, *, k=2, mode='strict'):
    if mode not in ('strict', 'offline_support') or k < 1:
        raise ValueError('Explicit valid retrieval mode and positive k required')
    origin = _time(query_origin) if mode == 'strict' else None
    if mode == 'strict' and origin is None:
        raise ValueError('Strict retrieval needs query origin')
    selected, seen = [], set()
    for case in candidates:
        identity = str(case['id'])
        if identity == query_id or identity in seen:
            continue
        seen.add(identity)
        similarity = float(case['similarity'])
        if not math.isfinite(similarity):
            raise ValueError('Nonfinite retrieval similarity')
        if mode == 'strict':
            case_origin, available = _time(case.get('origin')), _time(case.get('available_at'))
            if case_origin is None or available is None or not (case_origin < origin and available <= origin):
                continue
        selected.append(case)
    return sorted(selected, key=lambda c: (-float(c['similarity']), str(c['id'])))[:k]


def _number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Context must contain finite numbers')
    return format(value, '.5g')


def render_score(offset_hours, reference, points, scale, *, reference_only=False,
                 reference_model_description='separately adapted Chronos-2 model'):
    if not (len(offset_hours) == len(reference) == len(points)) or not len(points) or scale <= 0:
        raise ValueError('Reference, score and forecast horizon must agree')
    lines = ['Auxiliary reference forecast from a ' + reference_model_description + '. '
             'These are predictions, not observed future values. Reference numbers are divided '
             'by the current series history mean-absolute scale.']
    if not reference_only:
        lines.append('LLM assessment of the ORIGINAL scenario relative to that Chronos-2 reference. '
                     'A positive/negative score means evidence for above/below that reference, '
                     'not directly above/below DoubleCast. The score is dimensionless in [-1,1], '
                     'not a percentage and not a target-value adjustment. Confidence is the '
                     'assessor self-report. This is an interpretation of existing text, not a new event. '
                     'Do not count the same scenario effect twice.')
    lines.append('step | elapsed days from origin | reference/history-scale' +
                 ('' if reference_only else ' | signed score | confidence'))
    for i, (offset, value, point) in enumerate(zip(offset_hours, reference, points)):
        if float(point['offset_hours']) != float(offset):
            raise ValueError('Score times must match actual prediction leads in order')
        row = f'{i + 1} | {_number(float(offset) / 24)} | {_number(float(value) / scale)}'
        if not reference_only:
            score, confidence = float(point['score']), float(point['confidence'])
            if not (-1 <= score <= 1 and 0 <= confidence <= 1):
                raise ValueError('Invalid score/confidence')
            row += (' | ' + _number(score) + ' | ' + _number(confidence)
                    if point['supported'] else ' | unknown | unknown')
        lines.append(row)
    return '\n'.join(lines)


def render_memory(cases, *, mode, entity_relation='different_entities'):
    if mode not in ('strict', 'offline_support', 'dataset_interval_asof'):
        raise ValueError('Explicit memory mode required')
    if entity_relation not in ('different_entities', 'same_series'):
        raise ValueError('Explicit entity relation required')
    if not cases:
        return 'Retrieved examples: no eligible completed case. No memory evidence is available.'
    relation = ('different entities' if entity_relation == 'different_entities' else 'earlier windows of the same series')
    availability = ('These are entity-disjoint offline training-support examples; real publication '
                    'availability has not been established.' if mode == 'offline_support' else
                    'Every case and its outcome precede the current query by dataset interval and '
                    'monthly period-end proxies, not verified publication or revision timestamps.'
                    if mode == 'dataset_interval_asof' else
                    'Every case and its outcome were available before the current query origin.')
    lines = ['Retrieved completed examples from ' + relation + '. Their observed outcomes '
             'belong only to those examples and are NOT the outcome of the current query. '
             'Use analogous mechanisms cautiously; do not copy their numeric levels. ' + availability]
    for index, case in enumerate(cases):
        scale = float(case['scale'])
        if scale <= 0 or not math.isfinite(scale):
            raise ValueError('Positive finite case normalization scale required')
        prediction, outcome, leads = case['prediction'], case['outcome'], case['lead_days']
        if not (len(prediction) == len(outcome) == len(leads)) or not len(leads):
            raise ValueError('Case prediction and completed outcome horizons differ')
        vector = lambda values: '[' + ', '.join(_number(float(v) / scale) for v in values) + ']'
        lines.extend([f'Example {index + 1}; retrieval similarity={_number(case["similarity"])}.',
                      *([f'Case origin={case["origin"]}; completed-outcome period-end proxy={case["available_at"]}.']
                        if mode == 'dataset_interval_asof' else []),
                      'Original example context: ' + str(case['text']),
                      'All following values use this example own history mean-absolute scale.',
                      'Last six history values: ' + vector(case['x'][-6:]),
                      'Elapsed days after example origin: [' + ', '.join(map(_number, leads)) + ']',
                      'Original DoubleCast forecast: ' + vector(prediction),
                      'Later observed outcome of that example: ' + vector(outcome)])
    return '\n'.join(lines)


def assemble_context(original, score_text=None, memory_text=None):
    additions = [text for text in (score_text, memory_text) if text is not None]
    return original if not additions else original + '\n\n' + '\n\n'.join(additions)
