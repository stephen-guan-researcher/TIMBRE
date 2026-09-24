"""One non-thinking request at a time; no hidden retries or remote output execution."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import re
import ssl
import time
import urllib.error
import urllib.request

import certifi

from scripts.forecast_prompt_search import canonical, digest
from scripts.qwen_impact_protocol import validate_request
from . import ENDPOINT, GENERATION, MODELS
from .inputs import reference_identity
from .protocol import build_messages, parse_opinion, strict_json, missing_opinion
from .store import RETRYABLE, job_for_case, safe_receipt_path, write_receipt, file_sha256, now

FATAL_REASONS = {'redirect_refused', 'authentication_or_model_permission', 'model_identity_mismatch',
                 'thinking_enabled', 'response_identity_mismatch', 'unexpected_endpoint', 'provider_safety_failure'}

# Official Beijing hosted model limits, checked 2026-09-23. This is a capacity
# screen, NOT a tokenizer, a billed token count, or a cost estimate.
CAPACITY = {
    'qwen3.8-max-0902': dict(max_input=991808, context=1000000, max_output=131072,
        source='https://help.aliyun.com/zh/model-studio/qwen3-8-max'),
    'deepseek-v4-pro-0813': dict(max_input=1000000, context=1000000, max_output=393216,
        source='https://help.aliyun.com/en/model-studio/deepseek-v4-pro'),
    'kimi-k2.6': dict(max_input=229376, context=262144, max_output=16384,
        source='https://help.aliyun.com/zh/model-studio/kimi-k2-6')}


def capacity_preflight(payload):
    limit = CAPACITY[payload['model']]
    # All input text is retained. A twofold safety margin plus 8 KiB allowance
    # intentionally avoids treating characters/bytes as exact provider tokens.
    size = len(canonical(payload['messages']).encode())
    proxy = size + 8192
    ceiling = min(limit['max_input'], limit['context']-payload['max_tokens'])//2
    if payload['max_tokens'] > limit['max_output'] or proxy > ceiling:
        raise ValueError('input_capacity_unverified: full input exceeds conservative byte screen')
    return dict(method='utf8-bytes-plus-8192-with-twofold-margin', message_utf8_bytes=size,
                byte_proxy=proxy, proxy_ceiling=ceiling, provider_limits=limit,
                exact_input_tokens=None, status='conservative_screen_passed')


class FatalProviderError(RuntimeError):
    def __init__(self, reason):
        self.reason = reason if reason in FATAL_REASONS else 'provider_safety_failure'
        super().__init__(self.reason)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise FatalProviderError('redirect_refused')


def _safe_id(value):
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:/-]{1,200}', value) else None


def _retry_after(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return min(60., max(0., number)) if math.isfinite(number) else None


def official_transport(key: str, *, timeout_seconds: int = 120):
    if not isinstance(key, str) or not key.strip() or not 1 <= timeout_seconds <= 120:
        raise ValueError('credential and bounded timeout required')
    context = ssl.create_default_context(cafile=certifi.where())
    opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=context))

    def send(payload):
        request = urllib.request.Request(ENDPOINT, data=canonical(payload).encode(), method='POST',
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with opener.open(request, timeout=timeout_seconds) as response:
                if response.geturl() != ENDPOINT:
                    raise FatalProviderError('unexpected_endpoint')
                raw = response.read(4_000_001)
                if len(raw) > 4_000_000:
                    return dict(http_status=response.status, body=None, reason='response_too_large')
                try:
                    body = strict_json(raw)
                except (ValueError, UnicodeError):
                    body = None
                return dict(http_status=response.status, body=body,
                            request_id=_safe_id(response.headers.get('x-request-id')),
                            response_sha256=hashlib.sha256(raw).hexdigest(), retry_after=None)
        except urllib.error.HTTPError as error:
            # Error bodies may echo credentials. Persist only a bounded classification.
            raw = error.read(32_768)
            permission = any(word in raw.lower() for word in
                             (b'permission', b'unauthorized', b'modelnotfound', b'model not exist', b'access denied'))
            return dict(http_status=error.code, body=None, permission_error=permission,
                        request_id=_safe_id(error.headers.get('x-request-id')),
                        retry_after=_retry_after(error.headers.get('Retry-After')))
    return send


def make_payload(case: dict, model_id: str) -> dict:
    if model_id not in MODELS:
        raise ValueError('unconfigured model')
    validate_request(case['request'])
    reference = case['reference']
    if (case['record_id'] != case['request']['record_id'] or digest(case['request']) != case['input_sha256']
            or reference['input_sha256'] != case['input_sha256'] or reference['record_id'] != case['record_id']
            or reference['target_times'] != case['target_times']
            or reference['hours'] != case['request']['forecast_offsets_hours']
            or digest(reference_identity(reference)) != reference['reference_sha256']):
        raise ValueError('case/reference binding mismatch')
    payload = dict(model=model_id, messages=build_messages(case), **copy.deepcopy(GENERATION))
    capacity_preflight(payload)
    return payload


def is_retryable_http(status: int, *, phase: str) -> bool:
    return phase == 'full' and type(status) is int and status in RETRYABLE


def _reasoning_counts(value):
    result = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'reasoning_tokens':
                result.append(item)
            else:
                result.extend(_reasoning_counts(item))
    elif isinstance(value, list):
        for item in value:
            result.extend(_reasoning_counts(item))
    return result


def _interpret(reply, case, model_id):
    code = reply.get('http_status')
    if type(code) is not int:
        raise ValueError('missing HTTP status')
    if 300 <= code < 400:
        raise FatalProviderError('redirect_refused')
    if code in (401, 403, 404) or reply.get('permission_error'):
        raise FatalProviderError('authentication_or_model_permission')
    result = dict(http_status=code, request_id=_safe_id(reply.get('request_id')),
                  retry_after=_retry_after(reply.get('retry_after')), usage=None, usage_status='unavailable',
                  reasoning_usage_status='unavailable', returned_model=None, finish_reason=None,
                  raw_content=None, raw_content_sha256=None, opinion=None, reason=None)
    if code != 200:
        return dict(result, status='http_error', reason='http_error',
                    opinion=missing_opinion(case, status='call_failed', reason=f'http_{code}'))
    body = reply.get('body')
    if not isinstance(body, dict):
        return dict(result, status='invalid', reason='invalid_provider_json',
                    opinion=missing_opinion(case, status='invalid', reason='invalid_provider_json'))
    if body.get('model') != model_id:
        raise FatalProviderError('model_identity_mismatch')
    result['returned_model'] = body['model']
    result['request_id'] = result['request_id'] or _safe_id(body.get('id'))
    counts = _reasoning_counts(body.get('usage'))
    if any(type(x) not in (int, float) or not math.isfinite(x) or x != 0 for x in counts):
        raise FatalProviderError('thinking_enabled')
    result['reasoning_usage_status'] = 'reported_zero' if counts else 'unavailable'
    usage = body.get('usage')
    if (isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0
            for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))):
        result['usage'], result['usage_status'] = copy.deepcopy(usage), 'available'
    choices = body.get('choices')
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return dict(result, status='invalid', reason='invalid_choices',
                    opinion=missing_opinion(case, status='invalid', reason='invalid_choices'))
    message = choices[0].get('message')
    if not isinstance(message, dict):
        return dict(result, status='invalid', reason='invalid_message',
                    opinion=missing_opinion(case, status='invalid', reason='invalid_message'))
    if message.get('reasoning_content') not in (None, ''):
        raise FatalProviderError('thinking_enabled')
    raw = message.get('content')
    result['finish_reason'] = choices[0].get('finish_reason')
    if isinstance(raw, str):
        result['raw_content'] = raw; result['raw_content_sha256'] = hashlib.sha256(raw.encode()).hexdigest()
    if result['finish_reason'] != 'stop' or not isinstance(raw, str) or message.get('tool_calls'):
        return dict(result, status='invalid', reason='incomplete_or_nontext_response',
                    opinion=missing_opinion(case, status='invalid', reason='incomplete_or_nontext_response'))
    try:
        opinion = parse_opinion(raw, case)
    except ValueError as error:
        if str(error) == 'response identity mismatch':
            raise FatalProviderError('response_identity_mismatch') from None
        return dict(result, status='invalid', reason='invalid_opinion_json',
                    opinion=missing_opinion(case, status='invalid', reason='invalid_opinion_json'))
    return dict(result, status='completed', opinion=opinion)


def dispatch_job(case, model_id, store, output, *, transport, phase='pilot', retry=False) -> dict:
    output = Path(output).resolve()
    if output != store.path.parent:
        raise ValueError('receipt root differs from ledger root')
    payload = make_payload(case, model_id); job = job_for_case(case, model_id)
    attempt = store.claim(job['job_key'], phase=phase, retry=retry)
    if attempt is None:
        receipt = store.read_job_receipt(job['job_key'])
        return dict(receipt, reused=True) if receipt else dict(status=store.get_job(job['job_key'])['status'], reused=True)
    started = now(); tick = time.monotonic(); fatal = None; reply = None
    try:
        reply = transport(payload)
        result = _interpret(reply, case, model_id)
    except FatalProviderError as error:
        fatal = error.reason
        result = dict(status='fatal', reason=fatal,
                      opinion=missing_opinion(case, status='call_failed', reason=fatal))
    except Exception:
        # Timeout/unknown outcome may already have been billed. Never automatically reissue.
        result = dict(status='uncertain', reason='transport_or_unknown_outcome',
                      opinion=missing_opinion(case, status='call_failed', reason='uncertain'))
    receipt = dict(schema='expert-reference-receipt-v1', campaign_sha256=store.campaign_sha256,
        job_key=job['job_key'], job_identity=job['identity'], attempt_id=attempt,
        requested_model=model_id, payload_sha256=digest(payload), started_at=started,
        finished_at=now(), latency_seconds=time.monotonic()-tick, capacity_preflight=capacity_preflight(payload), **result)
    # Retain the success body including an offending thinking/identity response for audit.
    # Headers, error bodies and exception representations are never copied.
    if isinstance(reply, dict) and reply.get('http_status') == 200:
        receipt['raw_response'] = reply.get('body')
        receipt['raw_response_sha256'] = digest(reply.get('body'))
    path = safe_receipt_path(output/'receipts', job['job_key'], attempt)
    write_receipt(path, receipt)
    store.finish(attempt, status=receipt['status'], receipt_path=str(path), receipt_sha256=file_sha256(path))
    if fatal:
        raise FatalProviderError(fatal)
    return receipt


def validate_receipt_content(receipt, case, model_id):
    """The same reconstruction guards live completion, crash recovery and loading."""
    if receipt.get('payload_sha256') != digest(make_payload(case, model_id)):
        raise ValueError('receipt payload hash mismatch')
    if 'raw_response' in receipt:
        if digest(receipt['raw_response']) != receipt.get('raw_response_sha256'):
            raise ValueError('raw response hash mismatch')
        try:
            rebuilt = _interpret(dict(http_status=200, body=receipt['raw_response']), case, model_id)
        except FatalProviderError as error:
            rebuilt = dict(status='fatal', opinion=missing_opinion(case, status='call_failed', reason=error.reason))
    elif receipt['status'] == 'http_error':
        rebuilt = _interpret(dict(http_status=receipt.get('http_status'), body=None), case, model_id)
    elif receipt['status'] == 'uncertain':
        rebuilt = dict(status='uncertain', opinion=missing_opinion(case, status='call_failed', reason='uncertain'))
    elif receipt['status'] == 'fatal' and receipt.get('reason') in FATAL_REASONS:
        rebuilt = dict(status='fatal', opinion=missing_opinion(case, status='call_failed', reason=receipt['reason']))
    else:
        raise ValueError('raw response required for completed/invalid opinion')
    if rebuilt['status'] != receipt['status'] or rebuilt['opinion'] != receipt.get('opinion'):
        raise ValueError('normalized opinion differs from raw response')
    for key in ('raw_content', 'raw_content_sha256'):
        if key in rebuilt and receipt.get(key) != rebuilt[key]:
            raise ValueError('raw content binding mismatch')
    return rebuilt['opinion']
