import json
import sys

import pytest

from . import client as module


def test_logged_in_home_uses_openai_and_strips_api_credentials(tmp_path, monkeypatch):
    home = tmp_path / "login"
    home.mkdir()
    (home / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt"}))
    monkeypatch.setenv("GPT_CODEX_AUTH_HOME", str(home))
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.setenv(name, "unrelated-provider")
    captured = {}

    class Transport:
        def __init__(self, command, **kwargs):
            captured.update(command=command, **kwargs)

        def request(self, *args):
            return {}

        def notify(self, *args):
            pass

        def close(self):
            pass

    monkeypatch.setattr(module, "_JsonRpcTransport", Transport)
    monkeypatch.setattr(module.CodexAppServerClient, "_version", lambda self: "test")
    c = module.CodexAppServerClient(
        executable=sys.executable, base_url="https://unused.invalid", api_key="",
        run_dir=tmp_path / "run", skill_root=tmp_path,
    )
    try:
        assert c.provider == "openai"
        assert c.url is None
        assert captured["env"]["CODEX_HOME"] == str(c.codex_home)
        assert c.codex_home != home
        assert (c.codex_home / "auth.json").resolve() == home / "auth.json"
        assert 'model_provider="openai"' in captured["command"]
        assert all(k not in captured["env"] for k in (
            "OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"))
        assert not (tmp_path / "run" / "codex_home").exists()
    finally:
        c.close()
    assert not c.codex_home.exists()


def test_api_mode_still_requires_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GPT_CODEX_AUTH_HOME", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        module.CodexAppServerClient(
            executable=sys.executable, base_url="", api_key="",
            run_dir=tmp_path, skill_root=tmp_path,
        )


def test_failed_login_startup_closes_transport_and_temp_home(tmp_path, monkeypatch):
    home = tmp_path / "login"
    home.mkdir()
    (home / "auth.json").write_text("{}")
    monkeypatch.setenv("GPT_CODEX_AUTH_HOME", str(home))
    captured = {}

    class Transport:
        def __init__(self, command, **kwargs):
            captured["home"] = kwargs["env"]["CODEX_HOME"]

        def request(self, *args):
            raise TimeoutError("initialize")

        def close(self):
            captured["closed"] = True

    monkeypatch.setattr(module, "_JsonRpcTransport", Transport)
    monkeypatch.setattr(module.CodexAppServerClient, "_version", lambda self: "test")
    with pytest.raises(TimeoutError, match="initialize"):
        module.CodexAppServerClient(
            executable=sys.executable, base_url="", api_key="",
            run_dir=tmp_path / "run", skill_root=tmp_path,
        )
    assert captured["closed"]
    assert not module.Path(captured["home"]).exists()
    assert (home / "auth.json").read_text() == "{}"
