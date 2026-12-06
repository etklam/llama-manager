import os
from pathlib import Path

import pytest

from tool_manager import ToolManager


class Config:
    def __init__(self):
        self.values = {}

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value


def test_configured_tool_path_wins(tmp_path):
    config = Config()
    selected = tmp_path / "custom-server"
    config.set("paths.server_exe", str(selected))

    manager = ToolManager(config, tmp_path / "data", platform="linux")

    assert manager.resolve("llama-server") == selected


def test_bundled_default_is_platform_specific(tmp_path):
    manager = ToolManager(Config(), tmp_path / "data", platform="win32")

    assert manager.default_path("llama-server").name == "llama-server.exe"
    assert manager.default_path("ffprobe").name == "ffprobe.exe"


def test_check_requires_posix_execute_permission(tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX execute permission is not a Windows check")
    executable = tmp_path / "ffmpeg"
    executable.write_text("#!/bin/sh\n")
    os.chmod(executable, 0o644)
    manager = ToolManager(Config(), tmp_path / "data", platform="linux")

    status = manager.check("ffmpeg", executable)

    assert status.available is False
    assert "執行權限" in status.message


def test_inferzero_default_path_is_serverz(tmp_path):
    manager = ToolManager(Config(), tmp_path / "data", platform="win32")

    path = manager.default_path("inferzero")
    assert path.name == "serverz.exe"
    assert "inferzero" in path.parts


def test_inferzero_resolves_serverz_from_path(tmp_path, monkeypatch):
    # "inferzero" is the product name; the executable on PATH is "serverz".
    name = "serverz.exe" if os.name == "nt" else "serverz"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / name
    executable.write_text("#!/bin/sh\n")
    if os.name != "nt":
        executable.chmod(0o755)
    monkeypatch.setenv(
        "PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    manager = ToolManager(
        Config(), tmp_path / "data",
        platform="win32" if os.name == "nt" else "linux")

    assert manager.resolve("inferzero") == executable


def test_inferzero_probe_uses_help_not_version(tmp_path, monkeypatch):
    executable = tmp_path / "serverz.exe"
    executable.write_bytes(b"x")
    if os.name != "nt":
        # check() enforces the POSIX execute bit regardless of the platform
        # label used to pick the executable suffix.
        executable.chmod(0o755)
    manager = ToolManager(Config(), tmp_path / "data", platform="win32")
    calls = []

    class Result:
        returncode = 0
        stdout = "usage"
        stderr = ""

    monkeypatch.setattr(
        "tool_manager.subprocess.run",
        lambda args, **kwargs: calls.append(args) or Result(),
    )

    status = manager.check("inferzero", executable, probe=True)

    assert status.available is True
    assert calls == [[str(executable), "--help"]]


def test_set_path_uses_existing_config_key(tmp_path):
    config = Config()
    manager = ToolManager(config, tmp_path / "data")
    selected = tmp_path / "ffprobe"

    manager.set_path("ffprobe", selected)

    assert config.get("paths.ffprobe") == str(selected)
