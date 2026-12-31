"""Test the portable entry point without a graphical desktop or a network."""
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from nam2krig import executables

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.portable import launcher


def test_shortcut_downloads_once_and_preserves_existing_rig(tmp_path, monkeypatch):
    model = tmp_path / "My Amp.NAM"
    model.touch()
    cache = tmp_path / "cache"
    monkeypatch.setattr(launcher, "cache_dir", lambda: cache)

    def download(args):
        assert args == ["--out", str(cache / "di441.wav")]
        cache.mkdir()
        (cache / "di441.wav").touch()
        return 0

    fetch = Mock(side_effect=download)
    run = Mock(return_value=0)
    monkeypatch.setattr(launcher.fetch_reference_di, "main", fetch)
    monkeypatch.setattr(launcher.cli, "run_request", run)
    for _ in range(2):
        assert launcher.main([str(model)]) == 0
        req = run.call_args.args[0]
        assert req.nam == model and req.out == model.with_suffix(".krig")
        assert req.di == cache / "di441.wav"
    fetch.assert_called_once()
    req.out.write_bytes(b"existing")
    with pytest.raises(ValueError, match="Already exists"):
        launcher.main([str(model)])
    assert req.out.read_bytes() == b"existing"
    assert run.call_count == 2


def test_explicit_paths_skip_download_and_use_bundled_renderer(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    model = tmp_path / "model.nam"
    model.touch()
    run = Mock(return_value=2)
    monkeypatch.setattr(launcher.cli, "run_request", run)
    assert launcher.main(["--nam", str(model), "--out", "rig.krig", "--di", "di.wav"]) == 2
    req = run.call_args.args[0]
    assert req.nam_core == Path(executables.executable("render"))
    assert req.nam_core.parent == tmp_path / "helpers"
    assert req.di == Path("di.wav")


def test_failed_download_stops_before_conversion(tmp_path, monkeypatch):
    model = tmp_path / "amp.nam"
    model.touch()
    monkeypatch.setattr(launcher, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(launcher.fetch_reference_di, "main", lambda args: 2)
    run = Mock()
    monkeypatch.setattr(launcher.cli, "run_request", run)
    assert launcher.main([str(model)]) == 2
    run.assert_not_called()
