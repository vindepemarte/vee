from pydantic import BaseModel

from engine.config import Config
from engine.doctor import _active_llm_providers
from engine.llm.client import (LLMError, RoutedLLMClient, _fallback_client,
                               _json_only, _openrouter_messages, _provider_for,
                               _schema_name, _with_schema_instruction)


class SampleResponse(BaseModel):
    answer: str


def test_env_file_controls_provider_and_task_models(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("projects_dir: ./projects\n")
    (tmp_path / ".env").write_text(
        "VEE_LLM_PROVIDER=hybrid\n"
        "VEE_LLM_MODEL_DIRECTION=anthropic/claude-opus-4.8\n"
        "VEE_LLM_PROVIDER_VISION=local\n"
        "VEE_OPENROUTER_API_KEY=sk-test\n"
    )
    for key in (
        "VEE_LLM_PROVIDER",
        "VEE_LLM_MODEL_DIRECTION",
        "VEE_LLM_PROVIDER_VISION",
        "VEE_OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = Config.load(cfg_file)

    assert cfg.llm.provider == "hybrid"
    assert cfg.llm.model_direction == "anthropic/claude-opus-4.8"
    assert cfg.llm.provider_vision == "local"
    assert cfg.openrouter.api_key == "sk-test"
    assert _provider_for(cfg, "direction") == "openrouter"
    assert _provider_for(cfg, "vision") == "local"


def test_real_environment_overrides_env_file(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("projects_dir: ./projects\n")
    (tmp_path / ".env").write_text("VEE_LLM_PROVIDER=local\n")
    monkeypatch.setenv("VEE_LLM_PROVIDER", "openrouter")

    cfg = Config.load(cfg_file)

    assert cfg.llm.provider == "openrouter"


def test_doctor_does_not_require_local_for_pure_openrouter():
    cfg = Config(llm={"provider": "openrouter", "fallback_provider": "local"})

    assert _active_llm_providers(cfg) == {"openrouter"}


def test_openrouter_messages_attach_local_images_as_data_urls(tmp_path):
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"fake-jpg")
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "look"}]

    routed = _openrouter_messages(messages, [img])

    content = routed[-1]["content"]
    assert content[0] == {"type": "text", "text": "look"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_schema_name_is_openrouter_safe():
    schema = SampleResponse.model_json_schema()
    schema["title"] = "Sample Response!"

    assert _schema_name(schema) == "Sample_Response_"


def test_schema_instruction_is_embedded_in_system_prompt():
    schema = SampleResponse.model_json_schema()
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "go"}]

    out = _with_schema_instruction(messages, schema)

    assert out[0]["role"] == "system"
    assert "sys" in out[0]["content"]
    assert '"answer"' in out[0]["content"]
    assert "EXACT property names" in out[0]["content"]
    assert messages[0]["content"] == "sys"  # input not mutated


def test_schema_instruction_without_system_message():
    schema = SampleResponse.model_json_schema()
    out = _with_schema_instruction([{"role": "user", "content": "go"}], schema)

    assert out[0]["role"] == "system"
    assert '"answer"' in out[0]["content"]


def test_json_only_extracts_json_despite_surrounding_prose():
    raw = ('Here is my analysis first.\n'
           '{"answer": "ok", "note": "a {brace} in \\"text\\""}\n'
           'Hope this helps!')
    assert _json_only(raw) == '{"answer": "ok", "note": "a {brace} in \\"text\\""}'

    raw_array = "thinking...\n[1, 2, [3]] trailing words"
    assert _json_only(raw_array) == "[1, 2, [3]]"


def test_json_only_keeps_plain_json_intact():
    assert _json_only('{"answer": "ok"}') == '{"answer": "ok"}'
    assert _json_only('```json\n{"answer": "ok"}\n```') == '{"answer": "ok"}'


def test_json_only_rejects_empty_llm_content():
    try:
        _json_only(None)
    except LLMError as exc:
        assert "empty message content" in str(exc)
    else:
        raise AssertionError("expected LLMError")


def test_structured_falls_back_after_empty_primary_response(monkeypatch):
    calls: list[str] = []

    class EmptyClient:
        provider = "openrouter"
        model = "empty"

        def chat(self, *args, **kwargs):
            calls.append("openrouter")
            return None

        def unload(self):
            return None

        def is_available(self):
            return True

    class GoodClient:
        provider = "local"
        model = "ok"

        def chat(self, *args, **kwargs):
            calls.append("local")
            return '{"answer": "ok"}'

        def unload(self):
            return None

        def is_available(self):
            return True

    def fake_backend(cfg, provider, task):
        return EmptyClient() if provider == "openrouter" else GoodClient()

    monkeypatch.setattr("engine.llm.client._make_backend", fake_backend)
    cfg = Config(
        llm={"provider": "openrouter", "fallback_provider": "local"},
        openrouter={"api_key": "sk-test", "max_retries": 2},
    )

    result = RoutedLLMClient(cfg, "direction").structured(
        SampleResponse, system="sys", user="user")

    assert result.answer == "ok"
    assert calls == ["openrouter", "openrouter", "local"]


def test_fallback_ignores_failed_task_provider_and_model_override():
    cfg = Config(
        llm={
            "provider": "hybrid",
            "fallback_provider": "local",
            "provider_direction": "openrouter",
            "model_direction": "minimax/minimax-m3",
        },
        ollama={"model": "gemma4:12b"},
    )

    fallback = _fallback_client(cfg, "direction")

    assert fallback.provider == "local"
    assert fallback.model == "gemma4:12b"
