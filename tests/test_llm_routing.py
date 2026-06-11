from pydantic import BaseModel

from engine.config import Config
from engine.doctor import _active_llm_providers
from engine.llm.client import (_openrouter_messages, _provider_for,
                               _schema_name)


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
