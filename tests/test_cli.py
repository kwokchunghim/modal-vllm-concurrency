from __future__ import annotations

import pytest

from modal_vllm_concurrency import cli


def test_pins_fails_when_installed_modal_differs_from_pin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "version", lambda _package: "1.5.4")

    assert cli.main(["pins"]) == 1
    assert '"modal_installed": "1.5.4"' in capsys.readouterr().out


def test_pins_passes_when_installed_modal_matches_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "version", lambda _package: "1.7.0")

    assert cli.main(["pins"]) == 0
