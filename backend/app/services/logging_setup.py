"""Rotating backend file logging with strict API-key & auth-header secret scrubbing."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING, Callable, Iterable, Optional
from urllib.parse import quote

from app.config import AppConfig

if TYPE_CHECKING:
    from app.storage.settings_store import SettingsStore

DEFAULT_LOG_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 5
_FOXET_HANDLER_MARKER = "_foxet_rotating_handler"

_URL_SECRET_RE = re.compile(
    r"([?&](?:key|api_key|apikey|wskey|token|access_token)=)[^&\s\"']+",
    re.IGNORECASE,
)
_HEADER_SECRET_RE = re.compile(
    r"((?:Authorization|X-API-Key|x-goog-api-key|x-api-key)\s*:\s*)[^\r\n]+",
    re.IGNORECASE,
)
_BEARER_SECRET_RE = re.compile(
    r"(Bearer\s+)[A-Za-z0-9._\-~+/=]{8,}",
    re.IGNORECASE,
)


def scrub_text_with_secrets(text: str, secrets: Iterable[str]) -> str:
    """Scrub raw secrets, URL-encoded variants, query params, and auth headers from text."""
    if not text:
        return text

    cleaned = text
    unique_secrets = sorted(
        {str(s).strip() for s in secrets if s and str(s).strip()},
        key=len,
        reverse=True,
    )
    for secret in unique_secrets:
        cleaned = cleaned.replace(secret, "[REDACTED]")
        encoded = quote(secret, safe="")
        if encoded != secret:
            cleaned = cleaned.replace(encoded, "[REDACTED]")

    cleaned = _URL_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _HEADER_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _BEARER_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    return cleaned


class SecretScrubbingFilter(logging.Filter):
    """Filter scrubbing API keys and auth headers out of LogRecord messages."""

    def __init__(self, get_secrets: Callable[[], Iterable[str]]) -> None:
        super().__init__()
        self._get_secrets = get_secrets

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        scrubbed = scrub_text_with_secrets(rendered, self._get_secrets())
        record.msg = scrubbed
        record.args = ()
        if record.exc_text:
            record.exc_text = scrub_text_with_secrets(record.exc_text, self._get_secrets())
        return True


class _ScrubbingFormatter(logging.Formatter):
    def __init__(self, fmt: str, *, get_secrets: Callable[[], Iterable[str]]) -> None:
        super().__init__(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S")
        self._get_secrets = get_secrets

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return scrub_text_with_secrets(formatted, self._get_secrets())


def configure_rotating_logging(
    config: AppConfig,
    settings_store: SettingsStore,
    *,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
) -> logging.Handler:
    """Attach a 5 MB x 5 rotating scrubbed file handler to the foxet logger."""
    config.logs_dir.mkdir(parents=True, exist_ok=True)
    foxet_logger = logging.getLogger("foxet")
    foxet_logger.setLevel(logging.INFO)
    foxet_logger.propagate = False

    def _safe_secrets() -> list[str]:
        try:
            return settings_store.load().all_secret_values()
        except Exception:
            return []

    target_path = str(config.backend_log_file.resolve())
    for existing in list(foxet_logger.handlers):
        if getattr(existing, _FOXET_HANDLER_MARKER, False):
            foxet_logger.removeHandler(existing)
            try:
                existing.close()
            except Exception:
                pass

    handler = RotatingFileHandler(
        target_path,
        maxBytes=max(1024, int(max_bytes)),
        backupCount=max(1, int(backup_count)),
        encoding="utf-8",
        delay=True,
    )
    setattr(handler, _FOXET_HANDLER_MARKER, True)
    handler.setLevel(logging.INFO)
    handler.addFilter(SecretScrubbingFilter(_safe_secrets))
    handler.setFormatter(
        _ScrubbingFormatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            get_secrets=_safe_secrets,
        )
    )
    foxet_logger.addHandler(handler)
    return handler


def detach_rotating_log_handler(handler: Optional[logging.Handler]) -> None:
    """Flush, detach, and close the rotating log handler on shutdown."""
    if handler is None:
        return
    foxet_logger = logging.getLogger("foxet")
    if handler in foxet_logger.handlers:
        foxet_logger.removeHandler(handler)
    try:
        handler.flush()
    except Exception:
        pass
    try:
        handler.close()
    except Exception:
        pass
