"""Multi-failover capability-aware AI router (Gemini slots #1-#4, OpenRouter, Groq, Ollama)."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

from app.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    FOXET_USER_AGENT,
    AppConfig,
)
from app.models.settings import (
    AIProviderType,
    StoredAIProviderSlot,
    StoredSettings,
    TestAIProviderRequest,
    TestAIProviderResponse,
)
from app.services.http_client import create_ipv4_async_client, format_exception_message

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GEMINI_503_BACKOFF_SECONDS: tuple[float, ...] = (2.0, 5.0)
MAX_SLOT_COOLDOWN_SEC: float = 60.0

ModelT = TypeVar("ModelT", bound=BaseModel)

_VISION_MODEL_MARKERS = (
    "vision",
    "llava",
    "bakllava",
    "moondream",
    "minicpm-v",
    "qwen2-vl",
    "qwen2.5vl",
    "qwen-vl",
    "gemma3",
    "llama-4-scout",
    "llama-4-maverick",
    "llama3.2-vision",
    "-vl",
    "/vl",
)


class LLMRouterError(RuntimeError):
    """Raised when no usable AI slot succeeds for a prompt."""

    def __init__(self, message: str, warnings: Optional[list[str]] = None) -> None:
        super().__init__(message)
        self.warnings: list[str] = list(warnings or [])


class NoVisionSlotAvailableError(LLMRouterError):
    """Raised when no vision-capable AI slot is enabled or configured."""


class PayloadTooLargeError(LLMRouterError):
    """Raised when configured providers reject a request because the payload exceeds token/size limits (HTTP 413)."""


def _scrub_secret(text: str, secret: Optional[str]) -> str:
    if not text:
        return ""
    if not secret:
        return text
    stripped = secret.strip()
    if not stripped:
        return text
    return text.replace(stripped, "***")


def _strip_think_blocks(raw_text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by reasoning models before JSON extraction."""
    if not raw_text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.IGNORECASE | re.DOTALL)
    # Handle truncated unclosed <think> tags appearing right before JSON or alone.
    cleaned = re.sub(r"<think>.*?(?=[\{\[])", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    return cleaned.strip()


def _extract_openai_message_text(choice: dict[str, Any]) -> str:
    """Extract clean text from OpenAI-compatible choices, checking reasoning/fallback fields and stripping `<think>`."""
    message = choice.get("message") or {}
    candidates: list[Any] = [
        message.get("content"),
        message.get("output_text"),
        message.get("reasoning_content"),
        message.get("reasoning"),
        choice.get("text"),
    ]
    for raw in candidates:
        text = ""
        if isinstance(raw, list):
            parts = [str(part.get("text") or "") for part in raw if isinstance(part, dict)]
            text = "\n".join(p for p in parts if p)
        elif isinstance(raw, str):
            text = raw
        cleaned = _strip_think_blocks(text)
        if cleaned:
            return cleaned

    tool_calls = message.get("tool_calls") or []
    if isinstance(tool_calls, list):
        for tool_call in tool_calls:
            if isinstance(tool_call, dict):
                fn = tool_call.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str) and args.strip():
                    cleaned = _strip_think_blocks(args)
                    if cleaned:
                        return cleaned
    return ""


def _is_payload_too_large_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        if exc.response.status_code == 413:
            return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "413",
            "payload too large",
            "request entity too large",
            "request too large",
            "context length exceeded",
        )
    )


def _is_gemini_503_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 503:
        return True
    msg = str(exc).lower()
    return "503" in msg or "unavailable" in msg or "high demand" in msg or "overloaded" in msg


def _extract_json_payload(raw_text: str) -> Any:
    """Parse JSON from direct output, reasoning-stripped text, or markdown-fenced responses."""
    cleaned = _strip_think_blocks(raw_text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try finding the outermost JSON object or array if conversational wrapper appeared.
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(1))


def slot_supports_vision(slot: StoredAIProviderSlot, resolved_model: Optional[str] = None) -> bool:
    """Return True when the slot/model can handle multimodal image prompts.

    Text-only providers such as Groq (`llama-3.3-70b-versatile`) return False so
    vision verification skips them without placing them into cooldown for text.
    """
    if slot.provider == "gemini":
        return True
    model_str = (resolved_model or slot.model or "").strip().lower()
    if slot.provider == "openrouter":
        if any(text_only in model_str for text_only in ("gpt-oss-", "deepseek-r1-distill")):
            return False
        return True
    if slot.provider == "groq":
        return any(marker in model_str for marker in _VISION_MODEL_MARKERS)
    if slot.provider == "ollama":
        if not model_str:
            # Auto-detected at runtime via /api/tags; optimistically eligible until inspected,
            # or skipped without cooldown if the discovered local model is text-only.
            return True
        return any(marker in model_str for marker in _VISION_MODEL_MARKERS)
    return False


@dataclass
class VisionImageInput:
    """Encoded image payload sent alongside multimodal verification prompts."""

    data: bytes
    mime_type: str = "image/jpeg"


@dataclass
class LLMCallResult:
    """Parsed structured output plus attribution metadata."""

    data: BaseModel
    slot_id: str
    provider: AIProviderType
    model: str


@dataclass
class LLMRouterSession:
    """Per-job execution state tracking bounded slot cooldowns and model discovery."""

    router: LLMRouter
    settings: StoredSettings
    cooled_down_slots: dict[str, str] = field(default_factory=dict)
    cooldown_until: dict[str, float] = field(default_factory=dict)
    resolved_models: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    _wait_start_cb: Optional[Callable[[float, str], None]] = field(default=None, repr=False)
    _wait_end_cb: Optional[Callable[[], None]] = field(default=None, repr=False)

    def set_wait_callbacks(
        self,
        on_wait_start: Optional[Callable[[float, str], None]],
        on_wait_end: Optional[Callable[[], None]],
    ) -> None:
        self._wait_start_cb = on_wait_start
        self._wait_end_cb = on_wait_end

    def _default_model(self, slot: StoredAIProviderSlot) -> str:
        explicit = (slot.model or "").strip()
        if explicit:
            return explicit
        if slot.id in self.resolved_models:
            return self.resolved_models[slot.id]
        if slot.provider == "gemini":
            return self.router.config.gemini_model or DEFAULT_GEMINI_MODEL
        if slot.provider == "openrouter":
            return DEFAULT_OPENROUTER_MODEL
        if slot.provider == "groq":
            return DEFAULT_GROQ_MODEL
        return ""

    def _slot_is_configured(self, slot: StoredAIProviderSlot) -> bool:
        if not slot.enabled:
            return False
        if slot.provider == "ollama":
            return True
        return bool((slot.api_key or "").strip())

    def is_slot_cooling_down(self, slot_id: str) -> bool:
        """Return True if slot_id is actively cooling down, expiring capped 60s cooldowns automatically."""
        deadline = self.cooldown_until.get(slot_id)
        if deadline is not None:
            if self.router._clock_fn() >= deadline:
                self.cooldown_until.pop(slot_id, None)
                self.cooled_down_slots.pop(slot_id, None)
                return False
            return True
        return slot_id in self.cooled_down_slots

    def has_usable_text_slots(self) -> bool:
        return any(
            self._slot_is_configured(slot) and not self.is_slot_cooling_down(slot.id)
            for slot in self.settings.sorted_ai_slots()
        )

    def has_usable_vision_slots(self) -> bool:
        for slot in self.settings.sorted_ai_slots():
            if not self._slot_is_configured(slot) or self.is_slot_cooling_down(slot.id):
                continue
            model_hint = self._default_model(slot)
            if slot.provider == "ollama" and not model_hint:
                # Only count Ollama as vision-ready upfront if a model with vision tags is set
                # or let runtime check discover it; avoid triggering cloud vision solely for unconfigured Ollama.
                continue
            if slot_supports_vision(slot, model_hint):
                return True
        return False

    def mark_cooldown(
        self,
        slot: StoredAIProviderSlot,
        reason: str,
        *,
        duration_sec: Optional[float] = None,
    ) -> None:
        safe_reason = _scrub_secret(reason, slot.api_key).strip()
        capped_sec = min(
            MAX_SLOT_COOLDOWN_SEC,
            max(0.0, float(self.router._slot_cooldown_sec if duration_sec is None else duration_sec)),
        )
        self.cooldown_until[slot.id] = float(self.router._clock_fn()) + capped_sec
        self.cooled_down_slots[slot.id] = safe_reason
        warning = (
            f"AI slot {slot.name} ({slot.provider}) cooling down ({int(round(capped_sec))}s): {safe_reason}"
        )
        if warning not in self.warnings:
            self.warnings.append(warning)

    def mark_slot_cooldown_by_id(
        self,
        slot_id: str,
        reason: str,
        *,
        duration_sec: Optional[float] = None,
    ) -> None:
        """Cool down a slot looked up by ID (used when a slot returns a degraded partial batch)."""
        for slot in self.settings.sorted_ai_slots():
            if slot.id == slot_id:
                self.mark_cooldown(slot, reason, duration_sec=duration_sec)
                return

    async def _sleep_with_hooks(self, delay: float, reason: str) -> None:
        if delay <= 0.0:
            return
        if self._wait_start_cb is not None:
            self._wait_start_cb(delay, reason)
        try:
            await self.router._sleep_fn(delay)
        finally:
            if self._wait_end_cb is not None:
                self._wait_end_cb()

    async def generate_json(
        self,
        *,
        prompt: str,
        response_model: type[ModelT],
        system_instruction: Optional[str] = None,
        schema_json: Optional[dict[str, Any]] = None,
    ) -> tuple[ModelT, str, AIProviderType, str]:
        """Run a text JSON prompt across active slots in priority order."""
        return await self._execute_with_failover(
            prompt=prompt,
            response_model=response_model,
            system_instruction=system_instruction,
            schema_json=schema_json,
            images=None,
            require_vision=False,
        )

    async def generate_vision_json(
        self,
        *,
        prompt: str,
        images: list[VisionImageInput],
        response_model: type[ModelT],
        system_instruction: Optional[str] = None,
        schema_json: Optional[dict[str, Any]] = None,
    ) -> tuple[ModelT, str, AIProviderType, str]:
        """Run a multimodal vision JSON prompt across vision-capable slots only."""
        return await self._execute_with_failover(
            prompt=prompt,
            response_model=response_model,
            system_instruction=system_instruction,
            schema_json=schema_json,
            images=images,
            require_vision=True,
        )

    async def _execute_with_failover(
        self,
        *,
        prompt: str,
        response_model: type[ModelT],
        system_instruction: Optional[str],
        schema_json: Optional[dict[str, Any]],
        images: Optional[list[VisionImageInput]],
        require_vision: bool,
    ) -> tuple[ModelT, str, AIProviderType, str]:
        attempt_errors: list[str] = []
        eligible_found = False
        saw_payload_too_large = False

        for slot in self.settings.sorted_ai_slots():
            if not self._slot_is_configured(slot):
                continue
            if self.is_slot_cooling_down(slot.id):
                continue

            model_hint = self._default_model(slot)
            if require_vision and not slot_supports_vision(slot, model_hint):
                # Capability-aware skip: never cool down text-only slots like Groq during vision calls.
                continue

            if require_vision and slot.provider == "ollama" and not model_hint:
                try:
                    discovered = await self.router._discover_ollama_model(slot)
                except Exception as exc:
                    safe_err = _scrub_secret(format_exception_message(exc), slot.api_key)
                    self.mark_cooldown(slot, safe_err)
                    attempt_errors.append(f"{slot.id}: {safe_err}")
                    continue
                self.resolved_models[slot.id] = discovered
                model_hint = discovered
                if not slot_supports_vision(slot, model_hint):
                    continue

            eligible_found = True
            backoff_delays = GEMINI_503_BACKOFF_SECONDS if slot.provider == "gemini" else ()
            max_slot_attempts = 1 + len(backoff_delays)

            for attempt_idx in range(max_slot_attempts):
                try:
                    raw_text, used_model = await self.router._call_slot(
                        slot=slot,
                        model_override=model_hint or None,
                        prompt=prompt,
                        system_instruction=system_instruction,
                        response_model=response_model if slot.provider == "gemini" else None,
                        schema_json=schema_json,
                        images=images,
                        session_models=self.resolved_models,
                    )
                    payload = _extract_json_payload(raw_text)
                    parsed = response_model.model_validate(payload)
                    self.resolved_models[slot.id] = used_model
                    return parsed, slot.id, slot.provider, used_model
                except Exception as exc:
                    if (
                        slot.provider == "gemini"
                        and attempt_idx < len(backoff_delays)
                        and _is_gemini_503_error(exc)
                    ):
                        delay = backoff_delays[attempt_idx]
                        await self._sleep_with_hooks(
                            delay,
                            f"{slot.name} temporarily unavailable (503); retrying in {int(delay)}s...",
                        )
                        continue

                    safe_err = _scrub_secret(format_exception_message(exc), slot.api_key)
                    if _is_payload_too_large_error(exc):
                        saw_payload_too_large = True
                        attempt_errors.append(f"{slot.id}: {safe_err}")
                        break

                    self.mark_cooldown(slot, safe_err)
                    attempt_errors.append(f"{slot.id}: {safe_err}")
                    break

        if require_vision and not eligible_found and not attempt_errors:
            raise NoVisionSlotAvailableError(
                "No vision-capable AI provider slot is enabled and configured.",
                warnings=self.warnings,
            )
        summary = "; ".join(attempt_errors) if attempt_errors else "No enabled AI provider slot configured."
        if saw_payload_too_large:
            raise PayloadTooLargeError(summary, warnings=self.warnings)
        raise LLMRouterError(summary, warnings=self.warnings)


class _ProbeOkResponse(BaseModel):
    ok: bool = True


class LLMRouter:
    """Routes structured text and vision requests across configured AI provider slots."""

    def __init__(
        self,
        config: AppConfig,
        *,
        http_client: Optional[httpx.AsyncClient] = None,
        gemini_client_factory: Optional[Callable[[str], Any]] = None,
        sleep_fn: Optional[Callable[[float], Awaitable[None]]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
        slot_cooldown_sec: float = MAX_SLOT_COOLDOWN_SEC,
        timeout_sec: float = 25.0,
    ) -> None:
        self.config = config
        self._http_client = http_client
        self._gemini_client_factory = gemini_client_factory
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._clock_fn = clock_fn or time.monotonic
        self._slot_cooldown_sec = min(MAX_SLOT_COOLDOWN_SEC, max(0.0, float(slot_cooldown_sec)))
        self._timeout_sec = timeout_sec

    def new_session(self, settings: StoredSettings) -> LLMRouterSession:
        return LLMRouterSession(router=self, settings=settings)

    async def test_slot(
        self,
        slot_id: str,
        *,
        settings: StoredSettings,
        override: Optional[TestAIProviderRequest] = None,
    ) -> TestAIProviderResponse:
        """Run a fast live connectivity test for one AI slot without leaking keys."""
        slot = settings.get_slot(slot_id)
        if slot is None:
            raise KeyError(slot_id)

        has_model_override = override is not None and "model" in override.model_fields_set
        has_url_override = override is not None and "base_url" in override.model_fields_set

        resolved_model = (
            ((override.model or "").strip() or None)
            if has_model_override
            else slot.model
        )
        resolved_base_url = (
            ((override.base_url or "").strip() or (DEFAULT_OLLAMA_BASE_URL if slot.provider == "ollama" else None))
            if has_url_override
            else slot.base_url
        )

        merged_slot = StoredAIProviderSlot(
            id=slot.id,
            name=slot.name,
            provider=slot.provider,
            enabled=slot.enabled,
            priority=slot.priority,
            api_key=(
                override.api_key.strip()
                if override and override.api_key is not None and override.api_key.strip()
                else slot.api_key
            ),
            model=resolved_model,
            base_url=resolved_base_url,
        )

        if merged_slot.provider != "ollama" and not (merged_slot.api_key or "").strip():
            fallback_model = self._default_model_label(merged_slot)
            return TestAIProviderResponse(
                ok=False,
                slot_id=merged_slot.id,
                provider=merged_slot.provider,
                model=fallback_model,
                latency_ms=0,
                message="API key is not configured for this slot.",
            )

        started = time.perf_counter()
        session_models: dict[str, str] = {}
        try:
            raw_text, used_model = await self._call_slot(
                slot=merged_slot,
                model_override=merged_slot.model,
                prompt='Respond strictly with valid JSON matching {"ok": true}.',
                system_instruction="You are a connectivity test endpoint. Output valid JSON only.",
                response_model=_ProbeOkResponse if merged_slot.provider == "gemini" else None,
                schema_json=None,
                images=None,
                session_models=session_models,
                timeout_override=min(self._timeout_sec, 12.0),
            )
            payload = _extract_json_payload(raw_text)
            _ProbeOkResponse.model_validate(payload)
            elapsed_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
            return TestAIProviderResponse(
                ok=True,
                slot_id=merged_slot.id,
                provider=merged_slot.provider,
                model=used_model,
                latency_ms=elapsed_ms,
                message=f"Connected to {merged_slot.name} using {used_model}.",
            )
        except Exception as exc:
            elapsed_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
            safe_msg = _scrub_secret(format_exception_message(exc), merged_slot.api_key) or exc.__class__.__name__
            return TestAIProviderResponse(
                ok=False,
                slot_id=merged_slot.id,
                provider=merged_slot.provider,
                model=session_models.get(merged_slot.id) or self._default_model_label(merged_slot),
                latency_ms=elapsed_ms,
                message=safe_msg,
            )

    def _default_model_label(self, slot: StoredAIProviderSlot) -> str:
        if slot.model and slot.model.strip():
            return slot.model.strip()
        if slot.provider == "gemini":
            return self.config.gemini_model or DEFAULT_GEMINI_MODEL
        if slot.provider == "openrouter":
            return DEFAULT_OPENROUTER_MODEL
        if slot.provider == "groq":
            return DEFAULT_GROQ_MODEL
        return "auto-detect"

    async def _get_http_client(self, timeout_sec: float) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None:
            return self._http_client, False
        return create_ipv4_async_client(timeout=timeout_sec), True

    async def _discover_ollama_model(
        self,
        slot: StoredAIProviderSlot,
        *,
        timeout_override: Optional[float] = None,
    ) -> str:
        base_url = (slot.base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        client, owns_client = await self._get_http_client(timeout_override or self._timeout_sec)
        try:
            response = await client.get(
                f"{base_url}/api/tags",
                headers={"User-Agent": FOXET_USER_AGENT},
            )
            response.raise_for_status()
            data = response.json()
        finally:
            if owns_client:
                await client.aclose()

        models = data.get("models") or []
        for entry in models:
            if isinstance(entry, dict):
                name = str(entry.get("name") or entry.get("model") or "").strip()
                if name:
                    return name
        raise RuntimeError(f"Ollama at {base_url} reported no installed models.")

    async def _discover_groq_model(
        self,
        api_key: str,
        *,
        exclude_model: Optional[str] = None,
        timeout_override: Optional[float] = None,
    ) -> str:
        client, owns_client = await self._get_http_client(timeout_override or self._timeout_sec)
        try:
            response = await client.get(
                GROQ_MODELS_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": FOXET_USER_AGENT,
                },
            )
            response.raise_for_status()
            data = response.json()
        finally:
            if owns_client:
                await client.aclose()

        candidates: list[str] = []
        for item in data.get("data") or []:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id") or "").strip()
            lowered = model_id.lower()
            if not model_id or model_id == exclude_model:
                continue
            if any(
                skip in lowered
                for skip in (
                    "whisper",
                    "distil-whisper",
                    "tts",
                    "guard",
                    "safeguard",
                    "prompt-guard",
                    "allam",
                    "playai",
                    "orpheus",
                    "compound-beta",
                )
            ):
                continue
            candidates.append(model_id)

        if not candidates:
            raise RuntimeError("Groq /openai/v1/models returned no compatible chat models.")
        # Prefer llama-3.3-70b-versatile, then llama-3.1-8b-instant, then gpt-oss instruct models.
        for preferred in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b"):
            if preferred in candidates:
                return preferred
        return sorted(candidates)[0]

    async def _call_slot(
        self,
        *,
        slot: StoredAIProviderSlot,
        model_override: Optional[str],
        prompt: str,
        system_instruction: Optional[str],
        response_model: Optional[type[BaseModel]],
        schema_json: Optional[dict[str, Any]],
        images: Optional[list[VisionImageInput]],
        session_models: dict[str, str],
        timeout_override: Optional[float] = None,
    ) -> tuple[str, str]:
        timeout = timeout_override or self._timeout_sec

        if slot.provider == "gemini":
            model_name = (model_override or slot.model or self.config.gemini_model or DEFAULT_GEMINI_MODEL).strip()
            session_models[slot.id] = model_name
            text = await asyncio.wait_for(
                asyncio.to_thread(
                    self._call_gemini_sync,
                    api_key=(slot.api_key or "").strip(),
                    model_name=model_name,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_model=response_model,
                    schema_json=schema_json,
                    images=images,
                ),
                timeout=timeout,
            )
            return text, model_name

        if slot.provider == "openrouter":
            model_name = (model_override or slot.model or DEFAULT_OPENROUTER_MODEL).strip()
            session_models[slot.id] = model_name
            text = await self._call_openai_compatible(
                url=OPENROUTER_CHAT_URL,
                api_key=(slot.api_key or "").strip(),
                model_name=model_name,
                prompt=prompt,
                system_instruction=system_instruction,
                images=images,
                timeout=timeout,
                extra_headers={
                    "HTTP-Referer": "https://github.com/ItzMASB/foxet",
                    "X-Title": "Foxet",
                },
            )
            return text, model_name

        if slot.provider == "groq":
            user_explicit_model = (slot.model or "").strip()
            model_name = (model_override or user_explicit_model or DEFAULT_GROQ_MODEL).strip()
            session_models[slot.id] = model_name
            api_key = (slot.api_key or "").strip()
            try:
                text = await self._call_openai_compatible(
                    url=GROQ_CHAT_URL,
                    api_key=api_key,
                    model_name=model_name,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    images=images,
                    timeout=timeout,
                )
                return text, model_name
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else 0
                if status in (400, 404) and not user_explicit_model:
                    fallback_model = await self._discover_groq_model(
                        api_key,
                        exclude_model=model_name,
                        timeout_override=timeout,
                    )
                    session_models[slot.id] = fallback_model
                    text = await self._call_openai_compatible(
                        url=GROQ_CHAT_URL,
                        api_key=api_key,
                        model_name=fallback_model,
                        prompt=prompt,
                        system_instruction=system_instruction,
                        images=images,
                        timeout=timeout,
                    )
                    return text, fallback_model
                raise

        if slot.provider == "ollama":
            explicit_model = (model_override or slot.model or "").strip()
            model_name = explicit_model or await self._discover_ollama_model(
                slot,
                timeout_override=timeout,
            )
            session_models[slot.id] = model_name
            base_url = (slot.base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
            text = await self._call_ollama_chat(
                base_url=base_url,
                model_name=model_name,
                prompt=prompt,
                system_instruction=system_instruction,
                images=images,
                timeout=timeout,
            )
            return text, model_name

        raise ValueError(f"Unsupported AI provider: {slot.provider}")

    def _call_gemini_sync(
        self,
        *,
        api_key: str,
        model_name: str,
        prompt: str,
        system_instruction: Optional[str],
        response_model: Optional[type[BaseModel]],
        schema_json: Optional[dict[str, Any]],
        images: Optional[list[VisionImageInput]],
    ) -> str:
        if not api_key:
            raise ValueError("Gemini API key is missing.")
        client = (
            self._gemini_client_factory(api_key)
            if self._gemini_client_factory is not None
            else genai.Client(api_key=api_key)
        )
        contents: list[Any] = [prompt]
        if images:
            for image in images:
                contents.append(
                    genai_types.Part.from_bytes(
                        data=image.data,
                        mime_type=image.mime_type,
                    )
                )

        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": 0.2,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_model is not None:
            config_kwargs["response_schema"] = response_model
        elif schema_json is not None:
            config_kwargs["response_schema"] = schema_json

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents if len(contents) > 1 else prompt,
                config=genai_types.GenerateContentConfig(**config_kwargs),
            )
        except genai_errors.APIError as exc:
            raise RuntimeError(f"Gemini API error ({exc.code}): {exc}") from exc

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, BaseModel):
            return parsed.model_dump_json()
        if isinstance(parsed, dict):
            return json.dumps(parsed)

        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini returned an empty response body.")
        return text

    async def _call_openai_compatible(
        self,
        *,
        url: str,
        api_key: str,
        model_name: str,
        prompt: str,
        system_instruction: Optional[str],
        images: Optional[list[VisionImageInput]],
        timeout: float,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> str:
        if not api_key:
            raise ValueError("Provider API key is missing.")
        messages: list[dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})

        if images:
            user_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for image in images:
                b64 = base64.b64encode(image.data).decode("ascii")
                user_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{image.mime_type};base64,{b64}"},
                    }
                )
            messages.append({"role": "user", "content": user_parts})
        else:
            messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": FOXET_USER_AGENT,
        }
        if extra_headers:
            headers.update(extra_headers)

        client, owns_client = await self._get_http_client(timeout)
        try:
            for retry_idx in range(2):
                req_messages = list(messages)
                if retry_idx == 1:
                    req_messages.append(
                        {
                            "role": "user",
                            "content": "Return ONLY a valid raw JSON object with no markdown fences, no commentary, and no <think> tags.",
                        }
                    )
                payload: dict[str, Any] = {
                    "model": model_name,
                    "messages": req_messages,
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                }
                response = await client.post(url, headers=headers, json=payload)
                if response.status_code == 400 and "response_format" in response.text.lower():
                    # Some providers/models reject json_object response_format; retry once without it.
                    payload.pop("response_format", None)
                    response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()

                choices = data.get("choices") or []
                if not choices or not isinstance(choices[0], dict):
                    if retry_idx == 0:
                        continue
                    raise RuntimeError("OpenAI-compatible provider returned no choices.")
                content = _extract_openai_message_text(choices[0])
                if content:
                    return content
                if retry_idx == 1:
                    raise RuntimeError("OpenAI-compatible provider returned empty content.")
        finally:
            if owns_client:
                await client.aclose()

        raise RuntimeError("OpenAI-compatible provider returned empty content.")

    async def _call_ollama_chat(
        self,
        *,
        base_url: str,
        model_name: str,
        prompt: str,
        system_instruction: Optional[str],
        images: Optional[list[VisionImageInput]],
        timeout: float,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = [base64.b64encode(img.data).decode("ascii") for img in images]
        messages.append(user_msg)

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        }
        client, owns_client = await self._get_http_client(timeout)
        try:
            response = await client.post(
                f"{base_url}/api/chat",
                headers={"User-Agent": FOXET_USER_AGENT},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        finally:
            if owns_client:
                await client.aclose()

        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama returned empty content.")
        return content
