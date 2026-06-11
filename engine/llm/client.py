"""Routed LLM clients for local Ollama, OpenRouter, and logged-in CLIs.

The pipeline asks for a task route (direction, retakes, vision, qc). Config
and .env decide which backend/model handles that task.
"""
from __future__ import annotations

import base64
import json
import logging
import mimetypes
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..config import Config, ENGINE_ROOT, LLMProvider, OllamaCfg

log = logging.getLogger("vee.llm")

T = TypeVar("T", bound=BaseModel)

TEXT_TASKS = {"reasoning", "direction", "retakes", "animation"}


class LLMError(RuntimeError):
    pass


class StructuredClient(Protocol):
    provider: str
    model: str

    def chat(self, messages: list[dict], *, schema: dict | None = None,
             think: bool = False, images: list[Path] | None = None,
             temperature: float = 0.2, num_ctx: int = 16384) -> str: ...

    def unload(self) -> None: ...

    def is_available(self) -> bool: ...


class RoutedLLMClient:
    def __init__(self, cfg: Config, task: str = "reasoning"):
        self.cfg = cfg
        self.task = task
        provider = _provider_for(cfg, task)
        self._client = _make_backend(cfg, provider, task)
        self.provider = self._client.provider
        self.model = self._client.model

    def structured(self, response_model: type[T], *, system: str, user: str,
                   images: list[Path] | None = None, think: bool = False,
                   temperature: float = 0.2, num_ctx: int = 16384) -> T:
        if images and self.provider == "claude":
            fallback = _fallback_client(self.cfg, self.task)
            log.warning("claude CLI backend does not support image attachments; "
                        "falling back to %s for %s", fallback.provider, self.task)
            return fallback.structured(response_model, system=system, user=user,
                                       images=images, think=think,
                                       temperature=temperature, num_ctx=num_ctx)

        schema = response_model.model_json_schema()
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        last_err: Exception | None = None
        max_retries = _max_retries(self.cfg, self.provider)
        for attempt in range(1, max_retries + 1):
            raw = ""
            try:
                raw = self._client.chat(
                    messages, schema=schema, think=think, images=images,
                    temperature=temperature, num_ctx=num_ctx)
                return response_model.model_validate_json(_json_only(raw))
            except (ValidationError, json.JSONDecodeError) as e:
                last_err = e
                log.warning("%s output failed validation (attempt %d/%d): %s",
                            self.provider, attempt, max_retries, str(e)[:200])
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": ("Your previous answer did not match the required "
                                f"JSON schema. Error: {str(e)[:500]}\n"
                                "Answer again with ONLY valid JSON matching the schema."),
                })
            except (httpx.HTTPError, subprocess.SubprocessError, LLMError) as e:
                last_err = e
                log.warning("%s request failed (attempt %d/%d): %s",
                            self.provider, attempt, max_retries, str(e)[:300])
        fallback_provider = _fallback_provider_for(self.cfg, self.task)
        if fallback_provider != self.provider:
            log.warning("%s LLM call failed after %d attempts; falling back to %s for %s",
                        self.provider, max_retries, fallback_provider, self.task)
            fallback = _fallback_client(self.cfg, self.task)
            return fallback.structured(response_model, system=system, user=user,
                                       images=images, think=think,
                                       temperature=temperature, num_ctx=num_ctx)
        raise LLMError(
            f"{self.provider} LLM call failed after {max_retries} attempts: {last_err}")

    def unload(self) -> None:
        self._client.unload()

    def is_available(self) -> bool:
        return self._client.is_available()


class OllamaClient:
    provider = "local"

    def __init__(self, cfg: OllamaCfg):
        self.cfg = cfg
        self.model = cfg.model
        self._http = httpx.Client(base_url=cfg.base_url,
                                  timeout=httpx.Timeout(cfg.timeout_s))

    def chat(self, messages: list[dict], *, schema: dict | None = None,
             think: bool = False, images: list[Path] | None = None,
             temperature: float = 0.2, num_ctx: int = 16384) -> str:
        if images:
            messages = [dict(m) for m in messages]
            messages[-1]["images"] = [_b64(p) for p in images]
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": think,
            "keep_alive": self.cfg.keep_alive,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        if schema is not None:
            payload["format"] = schema
        resp = self._http.post("/api/chat", json=payload)
        if resp.status_code != 200:
            raise LLMError(f"ollama HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        if "error" in data:
            raise LLMError(f"ollama error: {data['error']}")
        return data["message"]["content"]

    def structured(self, response_model: type[T], *, system: str, user: str,
                   images: list[Path] | None = None, think: bool = False,
                   temperature: float = 0.2, num_ctx: int = 16384) -> T:
        tmp = Config(ollama=self.cfg)
        return RoutedLLMClient(tmp).structured(
            response_model, system=system, user=user, images=images,
            think=think, temperature=temperature, num_ctx=num_ctx)

    def unload(self) -> None:
        try:
            self._http.post("/api/chat", json={
                "model": self.model, "messages": [], "keep_alive": 0})
        except Exception:
            pass

    def is_available(self) -> bool:
        try:
            return self._http.get("/api/tags").status_code == 200
        except httpx.HTTPError:
            return False


class OpenRouterClient:
    provider = "openrouter"

    def __init__(self, cfg: Config, task: str):
        self.cfg = cfg
        self.task = task
        self.model = _model_for(cfg, "openrouter", task)
        if not cfg.openrouter.api_key:
            raise LLMError("VEE_OPENROUTER_API_KEY is required for OpenRouter")
        self._http = httpx.Client(
            base_url=cfg.openrouter.base_url,
            timeout=httpx.Timeout(cfg.openrouter.timeout_s),
            headers=_openrouter_headers(cfg),
        )

    def chat(self, messages: list[dict], *, schema: dict | None = None,
             think: bool = False, images: list[Path] | None = None,
             temperature: float = 0.2, num_ctx: int = 16384) -> str:
        routed = _openrouter_messages(messages, images)
        if schema is not None:
            # response_format alone is ignored by many models/providers, so
            # the schema is also spelled out in the system prompt.
            routed = _with_schema_instruction(routed, schema)
        payload: dict = {
            "model": self.model,
            "messages": routed,
            "temperature": temperature,
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": _schema_name(schema),
                    "schema": schema,
                },
            }
        if think:
            payload["reasoning"] = {"effort": "high"}
        resp = self._http.post("/chat/completions", json=payload)
        if resp.status_code != 200:
            raise LLMError(
                f"openrouter HTTP {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        if data.get("error"):
            raise LLMError(f"openrouter error: {data['error']}")
        choice = data["choices"][0]
        message = choice.get("message") or {}
        content = _content_text(message.get("content"))
        if not content or not content.strip():
            finish = choice.get("finish_reason") or "unknown"
            refusal = message.get("refusal") or ""
            detail = f", refusal={str(refusal)[:160]}" if refusal else ""
            raise LLMError(
                f"openrouter returned empty content for {self.task}/{self.model} "
                f"(finish_reason={finish}{detail})")
        return content

    def unload(self) -> None:
        return None

    def is_available(self) -> bool:
        try:
            return self._http.get("/models").status_code == 200
        except httpx.HTTPError:
            return False


class CodexCliClient:
    provider = "codex"

    def __init__(self, cfg: Config, task: str):
        self.cfg = cfg
        self.task = task
        self.model = _model_for(cfg, "codex", task)

    def chat(self, messages: list[dict], *, schema: dict | None = None,
             think: bool = False, images: list[Path] | None = None,
             temperature: float = 0.2, num_ctx: int = 16384) -> str:
        prompt = _cli_prompt(messages, schema)
        with tempfile.TemporaryDirectory(prefix="vee_codex_") as td:
            tmp = Path(td)
            schema_file = tmp / "schema.json"
            out_file = tmp / "response.json"
            schema_file.write_text(json.dumps(schema or {"type": "object"}))
            cmd = [
                self.cfg.cli_llm.codex_bin, "exec",
                "-C", str(ENGINE_ROOT),
                "--sandbox", "read-only",
                "--ask-for-approval", "never",
                "--output-schema", str(schema_file),
                "--output-last-message", str(out_file),
            ]
            if self.model:
                cmd += ["-m", self.model]
            for image in images or []:
                cmd += ["--image", str(image)]
            cmd += ["-"]
            subprocess.run(cmd, input=prompt, check=True, capture_output=True, text=True,
                           timeout=self.cfg.cli_llm.timeout_s)
            return out_file.read_text() if out_file.exists() else ""

    def unload(self) -> None:
        return None

    def is_available(self) -> bool:
        return _bin_ok(self.cfg.cli_llm.codex_bin)


class ClaudeCliClient:
    provider = "claude"

    def __init__(self, cfg: Config, task: str):
        self.cfg = cfg
        self.task = task
        self.model = _model_for(cfg, "claude", task)

    def chat(self, messages: list[dict], *, schema: dict | None = None,
             think: bool = False, images: list[Path] | None = None,
             temperature: float = 0.2, num_ctx: int = 16384) -> str:
        if images:
            raise LLMError("claude CLI backend does not support image attachments")
        cmd = [
            self.cfg.cli_llm.claude_bin,
            "--print",
            "--output-format", "text",
            "--permission-mode", "dontAsk",
            "--tools", "",
            "--json-schema", json.dumps(schema or {"type": "object"}),
        ]
        if self.model:
            cmd += ["--model", self.model]
        if think:
            cmd += ["--effort", "high"]
        res = subprocess.run(cmd, input=_cli_prompt(messages, schema),
                             check=True, capture_output=True, text=True,
                             timeout=self.cfg.cli_llm.timeout_s)
        return res.stdout

    def unload(self) -> None:
        return None

    def is_available(self) -> bool:
        return _bin_ok(self.cfg.cli_llm.claude_bin)


def client_for(cfg: Config, task: str = "reasoning") -> RoutedLLMClient:
    return RoutedLLMClient(cfg, task=task)


def _make_backend(cfg: Config, provider: LLMProvider,
                  task: str) -> StructuredClient:
    if provider == "local":
        local_cfg = cfg.ollama.model_copy(update={"model": _model_for(cfg, "local", task)})
        return OllamaClient(local_cfg)
    if provider == "openrouter":
        return OpenRouterClient(cfg, task)
    if provider == "codex":
        return CodexCliClient(cfg, task)
    if provider == "claude":
        return ClaudeCliClient(cfg, task)
    if provider == "hybrid":
        return _make_backend(cfg, _hybrid_provider(task), task)
    raise LLMError(f"unsupported LLM provider: {provider}")


def _provider_for(cfg: Config, task: str) -> LLMProvider:
    override = getattr(cfg.llm, f"provider_{task}", None)
    if override:
        return override
    if cfg.llm.provider == "hybrid":
        return _hybrid_provider(task)
    return cfg.llm.provider


def _hybrid_provider(task: str) -> LLMProvider:
    return "openrouter" if task in TEXT_TASKS else "local"


def _fallback_client(cfg: Config, task: str) -> RoutedLLMClient:
    fallback = _fallback_provider_for(cfg, task)
    llm = cfg.llm.model_copy(update={
        "provider": fallback,
        f"provider_{task}": None,
        f"model_{task}": "",
    })
    return RoutedLLMClient(cfg.model_copy(update={
        "llm": llm
    }), task=task)


def _fallback_provider_for(cfg: Config, task: str) -> LLMProvider:
    fallback = cfg.llm.fallback_provider
    if fallback == "hybrid":
        fallback = _hybrid_provider(task)
    return fallback


def _model_for(cfg: Config, provider: LLMProvider, task: str) -> str:
    task_model = getattr(cfg.llm, f"model_{task}", "")
    if task_model:
        return task_model
    if task == "animation" and cfg.llm.model_direction:
        return cfg.llm.model_direction
    if provider == "local":
        return cfg.ollama.model
    if provider == "openrouter":
        return cfg.llm.default_openrouter_model
    if provider == "codex":
        return cfg.llm.default_codex_model
    if provider == "claude":
        return cfg.llm.default_claude_model
    return ""


def _max_retries(cfg: Config, provider: str) -> int:
    if provider == "openrouter":
        return cfg.openrouter.max_retries
    if provider == "local":
        return cfg.ollama.max_retries
    return 1


def _openrouter_headers(cfg: Config) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {cfg.openrouter.api_key}",
        "Content-Type": "application/json",
        "X-Title": cfg.openrouter.app_name,
    }
    if cfg.openrouter.site_url:
        headers["HTTP-Referer"] = cfg.openrouter.site_url
    return headers


def _openrouter_messages(messages: list[dict],
                         images: list[Path] | None = None) -> list[dict]:
    if not images:
        return messages
    out = [dict(m) for m in messages]
    text = out[-1].get("content", "")
    content: list[dict] = [{"type": "text", "text": text}]
    for image in images:
        content.append({
            "type": "image_url",
            "image_url": {"url": _data_url(image)},
        })
    out[-1]["content"] = content
    return out


SCHEMA_INSTRUCTION = (
    "Your entire reply must be a single JSON value that validates against the "
    "JSON Schema below. Use the EXACT property names from the schema, include "
    "every required property, and add no extra properties, markdown fences, "
    "or prose around the JSON.\n\nJSON Schema:\n{schema}"
)


def _with_schema_instruction(messages: list[dict], schema: dict) -> list[dict]:
    instruction = SCHEMA_INSTRUCTION.format(
        schema=json.dumps(schema, ensure_ascii=False))
    out = [dict(m) for m in messages]
    for m in out:
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            m["content"] = f"{m['content']}\n\n{instruction}"
            return out
    out.insert(0, {"role": "system", "content": instruction})
    return out


def _schema_name(schema: dict) -> str:
    title = str(schema.get("title") or "vee_response")
    cleaned = "".join(c if c.isalnum() or c == "_" else "_" for c in title)
    return cleaned[:60] or "vee_response"


def _cli_prompt(messages: list[dict], schema: dict | None) -> str:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    user = "\n\n".join(m["content"] for m in messages if m["role"] == "user")
    schema_text = json.dumps(schema or {}, ensure_ascii=False)
    return (
        f"{system}\n\n"
        "Return only valid JSON matching this JSON Schema. Do not include "
        "markdown fences, explanations, or surrounding text.\n\n"
        f"JSON Schema:\n{schema_text}\n\n"
        f"User request:\n{user}"
    )


def _json_only(raw: str | None) -> str:
    if raw is None:
        raise LLMError("LLM returned empty message content")
    if not isinstance(raw, str):
        raise LLMError(f"LLM returned non-text content: {type(raw).__name__}")
    text = raw.strip()
    if not text:
        raise LLMError("LLM returned empty message content")
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0],
                default=-1)
    if start < 0:
        return text
    balanced = _balanced_json(text, start)
    return balanced if balanced is not None else text[start:]


def _balanced_json(text: str, start: int) -> str | None:
    """Slice the first complete JSON object/array out of surrounding prose
    (reasoning preambles before it, commentary after it)."""
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _content_text(content: object) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{_b64(path)}"


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _bin_ok(binary: str) -> bool:
    import shutil
    return shutil.which(binary) is not None or Path(binary).exists()
