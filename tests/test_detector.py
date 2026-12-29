"""Choosing a device and pinning weights, without torch or a download."""
import sys
import types

import pytest

from vtrack.config import Config
from vtrack.detector import PINNED_WEIGHTS, pick_device, resolve_weights


@pytest.mark.parametrize("wanted, cuda, mps, used", [
    ("auto", True, False, "cuda:0"), ("auto", False, True, "mps"), ("auto", False, False, "cpu"),
    ("cuda:1", True, False, "cuda:1"), ("cuda:0", False, True, "cpu"), ("cpu", True, True, "cpu")])
def test_device(wanted, cuda, mps, used):
    assert pick_device(wanted, cuda, mps) == used


@pytest.fixture
def hub(monkeypatch):
    """A stand-in for huggingface_hub that records which revision was asked for."""
    asked = []
    fake = types.ModuleType("huggingface_hub")
    fake.list_repo_files = lambda repo, revision=None: ["README.md", "last.pt", "best.pt"]
    fake.hf_hub_download = lambda repo, name, revision=None: asked.append((repo, name, revision)) or name
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    return asked


def test_default_weights_are_pinned(hub):
    model = Config().detect.model
    resolve_weights(model)
    assert hub == [(model, "best.pt", PINNED_WEIGHTS[model])]
    assert len(PINNED_WEIGHTS[model]) == 40


def test_explicit_revision_wins_and_unpinned_weights_warn(hub, capsys):
    resolve_weights("someone/model@abc123")
    assert hub[-1] == ("someone/model", "best.pt", "abc123")
    resolve_weights("someone/model")
    assert "not pinned" in capsys.readouterr().out
