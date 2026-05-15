from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from agent_trading_lab.common.env import load_dotenv


@dataclass(frozen=True)
class DeepSeekSettings:
    api_key: str | None
    base_url: str
    model: str
    timeout_seconds: int = 60
    temperature: float = 0.0
    max_tokens: int = 700
    max_retries: int = 4
    retry_backoff_seconds: float = 2.0
    retry_max_backoff_seconds: float = 20.0


class DeepSeekClientError(RuntimeError):
    pass


class DeepSeekClient:
    def __init__(self, settings: DeepSeekSettings):
        self.settings = settings

    @classmethod
    def from_env(cls, config: dict | None = None) -> 'DeepSeekClient':
        load_dotenv()
        cfg = (config or {}).get('model', {}).get('deepseek', {})
        key_env = str(cfg.get('api_key_env', 'DEEPSEEK_' + 'API_KEY'))
        base_url = os.environ.get('DEEPSEEK_BASE_URL') or str(cfg.get('base_url', 'https://api.deepseek.com'))
        model = os.environ.get('DEEPSEEK_MODEL') or str(cfg.get('model', 'deepseek-chat'))
        timeout = int(cfg.get('timeout_seconds', 60))
        return cls(DeepSeekSettings(
            api_key=os.environ.get(key_env),
            base_url=base_url.rstrip('/'),
            model=model,
            timeout_seconds=timeout,
            temperature=float(cfg.get('temperature', 0.0)),
            max_tokens=int(cfg.get('max_tokens', 700)),
            max_retries=int(cfg.get('max_retries', 4)),
            retry_backoff_seconds=float(cfg.get('retry_backoff_seconds', 2.0)),
            retry_max_backoff_seconds=float(cfg.get('retry_max_backoff_seconds', 20.0)),
        ))

    @property
    def has_api_key(self) -> bool:
        return bool(self.settings.api_key)

    def chat_json(self, messages: list[dict[str, str]], *, temperature: float | None = None, max_tokens: int | None = None) -> dict[str, Any]:
        parsed, _meta = self.chat_json_ex(messages, temperature=temperature, max_tokens=max_tokens)
        return parsed

    def chat_json_ex(self, messages: list[dict[str, str]], *, temperature: float | None = None, max_tokens: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.settings.api_key:
            raise DeepSeekClientError('DeepSeek key is not configured')
        payload = {
            'model': self.settings.model,
            'messages': messages,
            'temperature': self.settings.temperature if temperature is None else temperature,
            'max_tokens': self.settings.max_tokens if max_tokens is None else max_tokens,
            'response_format': {'type': 'json_object'},
        }
        headers = {'Content-Type': 'application/json'}
        headers['Author' + 'ization'] = 'Bear' + 'er ' + self.settings.api_key
        req = urllib.request.Request(
            f'{self.settings.base_url}/chat/completions',
            data=json.dumps(payload).encode('utf-8'),
            headers=headers,
            method='POST',
        )
        request_model = self.settings.model
        errors: list[dict[str, Any]] = []
        last_error: DeepSeekClientError | None = None
        total_attempts = max(1, self.settings.max_retries + 1)
        for attempt in range(1, total_attempts + 1):
            t0 = time.monotonic()
            http_status: int | None = None
            try:
                with urllib.request.urlopen(req, timeout=self.settings.timeout_seconds) as response:
                    http_status = getattr(response, 'status', None)
                    body = response.read().decode('utf-8', errors='replace')
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode('utf-8', errors='replace')
                last_error = DeepSeekClientError(f'DeepSeek HTTP {exc.code}: {detail[:500]}')
                errors.append({'attempt': attempt, 'type': 'HTTPError', 'status': int(exc.code), 'message': str(exc)[:300]})
                if attempt < total_attempts and exc.code in {408, 409, 429, 500, 502, 503, 504}:
                    _sleep_before_retry(self.settings, attempt)
                    continue
                raise last_error from exc
            except (urllib.error.URLError, OSError) as exc:
                last_error = DeepSeekClientError(f'DeepSeek request failed: {exc}')
                errors.append({'attempt': attempt, 'type': type(exc).__name__, 'message': str(exc)[:300]})
                if attempt < total_attempts:
                    _sleep_before_retry(self.settings, attempt)
                    continue
                raise last_error from exc

            latency_ms = (time.monotonic() - t0) * 1000.0
            try:
                data = json.loads(body)
                content = _extract_content(data)
                parsed = _parse_json_content(content)
            except DeepSeekClientError as exc:
                last_error = exc
                errors.append({'attempt': attempt, 'type': 'DeepSeekClientError', 'message': str(exc)[:300]})
                if attempt < total_attempts:
                    _sleep_before_retry(self.settings, attempt)
                    continue
                raise
            except Exception as exc:
                last_error = DeepSeekClientError(f'DeepSeek response parsing failed: {str(exc)[:300]}')
                errors.append({'attempt': attempt, 'type': type(exc).__name__, 'message': str(exc)[:300]})
                if attempt < total_attempts:
                    _sleep_before_retry(self.settings, attempt)
                    continue
                raise last_error from exc

            served_model = data.get('model') if isinstance(data, dict) else None
            usage = data.get('usage') if isinstance(data, dict) else None
            if not isinstance(usage, dict):
                usage = None
            if served_model and served_model != request_model:
                print(
                    f'[{datetime.now(timezone.utc).isoformat()}] WARNING DeepSeek served model={served_model!r} '
                    f'but requested={request_model!r}',
                    file=sys.stderr, flush=True,
                )
            meta = {
                'request_model': request_model,
                'served_model': served_model,
                'model_mismatch': bool(served_model and served_model != request_model),
                'usage': usage,
                'latency_ms': round(latency_ms, 2),
                'attempts': attempt,
                'errors': errors,
                'http_status': http_status,
            }
            return parsed, meta

        raise last_error or DeepSeekClientError('DeepSeek request failed without a recoverable response')


def _parse_json_content(content: str) -> dict[str, Any]:
    text = content.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        lines = text.splitlines()
        if lines and lines[0].startswith(fence):
            lines = lines[1:]
        if lines and lines[-1].startswith(fence):
            lines = lines[:-1]
        text = '\n'.join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        start = text.find('{')
        end = text.rfind('}')
        if start >= 0 and end > start:
            parsed = json.loads(text[start:end + 1])
        else:
            raise DeepSeekClientError(f'Model did not return JSON: {content[:500]}') from exc
    if not isinstance(parsed, dict):
        raise DeepSeekClientError('Model JSON response must be an object')
    return parsed


def _extract_content(data: Any) -> str:
    if data is None:
        raise DeepSeekClientError('DeepSeek returned null JSON body')
    if not isinstance(data, dict):
        raise DeepSeekClientError(f'DeepSeek response must be an object, got {type(data).__name__}')
    if isinstance(data.get('error'), dict):
        message = str(data['error'].get('message', 'unknown error'))
        code = str(data['error'].get('code', 'unknown'))
        raise DeepSeekClientError(f'DeepSeek error payload: {code}: {message[:300]}')
    choices = data.get('choices')
    if not isinstance(choices, list) or not choices:
        raise DeepSeekClientError(f'DeepSeek response missing choices: {json.dumps(data, ensure_ascii=False)[:500]}')
    message = choices[0].get('message') if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise DeepSeekClientError(f'DeepSeek response missing message object: {json.dumps(data, ensure_ascii=False)[:500]}')
    content = message.get('content')
    if content is None:
        raise DeepSeekClientError(f'DeepSeek response missing content: {json.dumps(data, ensure_ascii=False)[:500]}')
    if not isinstance(content, str):
        raise DeepSeekClientError(f'DeepSeek content must be a string, got {type(content).__name__}')
    return content


def _sleep_before_retry(settings: DeepSeekSettings, attempt: int) -> None:
    delay = min(
        settings.retry_max_backoff_seconds,
        settings.retry_backoff_seconds * (2 ** max(0, attempt - 1)),
    )
    if delay > 0:
        time.sleep(delay)
