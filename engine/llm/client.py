"""Ollama client for Gemma 4: schema-constrained JSON calls with retries.

Gemma 4 is a thinking model — Ollama returns reasoning in `message.thinking`.
We disable thinking by default (fast, deterministic pipeline calls) and allow
it for the direction stage where editorial judgment benefits.

Structured output uses Ollama's `format` parameter (a JSON schema): the
server constrains decoding so responses parse. We still validate with
pydantic and retry with the error appended, belt and braces.
"""
from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..config import OllamaCfg

log = logging.getLogger("vee.llm")

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, cfg: OllamaCfg):
        self.cfg = cfg
        self._http = httpx.Client(base_url=cfg.base_url,
                                  timeout=httpx.Timeout(cfg.timeout_s))

    # ------------------------------------------------------------ low level
    def chat(self, messages: list[dict], *, schema: dict | None = None,
             think: bool = False, images: list[Path] | None = None,
             temperature: float = 0.2, num_ctx: int = 16384) -> str:
        if images:
            messages = [dict(m) for m in messages]
            messages[-1]["images"] = [_b64(p) for p in images]
        payload: dict = {
            "model": self.cfg.model,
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

    def unload(self) -> None:
        """Free unified memory immediately (next stage may need it)."""
        try:
            self._http.post("/api/chat", json={
                "model": self.cfg.model, "messages": [], "keep_alive": 0})
        except Exception:
            pass

    # ------------------------------------------------------------ typed call
    def structured(self, response_model: type[T], *, system: str, user: str,
                   images: list[Path] | None = None, think: bool = False,
                   temperature: float = 0.2, num_ctx: int = 16384) -> T:
        """Call the model and parse the response into `response_model`."""
        schema = response_model.model_json_schema()
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        last_err: Exception | None = None
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                raw = self.chat(messages, schema=schema, think=think,
                                images=images, temperature=temperature,
                                num_ctx=num_ctx)
                return response_model.model_validate_json(raw)
            except (ValidationError, json.JSONDecodeError) as e:
                last_err = e
                log.warning("LLM output failed validation (attempt %d/%d): %s",
                            attempt, self.cfg.max_retries, str(e)[:200])
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": ("Your previous answer did not match the required "
                                f"JSON schema. Error: {str(e)[:500]}\n"
                                "Answer again with ONLY valid JSON matching the schema."),
                })
            except httpx.HTTPError as e:
                last_err = e
                log.warning("ollama request failed (attempt %d/%d): %s",
                            attempt, self.cfg.max_retries, e)
        raise LLMError(f"LLM call failed after {self.cfg.max_retries} attempts: {last_err}")

    def is_available(self) -> bool:
        try:
            return self._http.get("/api/tags").status_code == 200
        except httpx.HTTPError:
            return False


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()
