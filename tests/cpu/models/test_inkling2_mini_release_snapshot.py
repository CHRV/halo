"""Where Inkling-2-Mini's quantized experts read the release checkpoint (_release_snapshot), and the check that it is
the checkpoint the model loaded (_verify_release_matches): a local directory as is, the cached snapshot at the config's
commit, the repo's only cached snapshot when the config names no commit (a fresh Hub cache holding the pinned commit
and no main), main's among several, a refusal when several snapshots and no main leave the commit unknown; and a
loaded parameter that is not the release's first expert refused."""

from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import constants as hub_constants

from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.models.families.inkling2_mini_kernels import (
    _dequantize_as_loaded,
    _release_snapshot,
    _verify_release_matches,
)

REPO = "org/model"
COMMIT_A, COMMIT_B = "a" * 40, "b" * 40


@pytest.fixture
def hub_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    return tmp_path / "hub" / "models--org--model"


def _snapshots(root, commits, main=None):
    for commit in commits:
        (root / "snapshots" / commit).mkdir(parents=True)
        (root / "snapshots" / commit / "config.json").write_text("{}")
    if main is not None:
        (root / "refs").mkdir(parents=True)
        (root / "refs" / "main").write_text(main)


def _config(commit=None, name=REPO):
    return SimpleNamespace(_name_or_path=name, _commit_hash=commit)


def test_a_local_directory_is_read_as_is(tmp_path):
    assert _release_snapshot(_config(name=str(tmp_path))) == str(tmp_path)


def test_the_config_commit_wins(hub_cache):
    _snapshots(hub_cache, [COMMIT_A, COMMIT_B], main=COMMIT_B)
    assert _release_snapshot(_config(COMMIT_A)) == str(hub_cache / "snapshots" / COMMIT_A)


def test_the_only_snapshot_answers_without_a_commit(hub_cache):
    _snapshots(hub_cache, [COMMIT_A])
    assert _release_snapshot(_config()) == str(hub_cache / "snapshots" / COMMIT_A)


def test_main_answers_among_several_snapshots(hub_cache):
    _snapshots(hub_cache, [COMMIT_A, COMMIT_B], main=COMMIT_B)
    assert _release_snapshot(_config()) == str(hub_cache / "snapshots" / COMMIT_B)


def test_several_snapshots_and_no_main_are_refused(hub_cache):
    _snapshots(hub_cache, [COMMIT_A, COMMIT_B])
    with pytest.raises(ValueError, match="2 snapshots"):
        _release_snapshot(_config())


def _nvfp4_bank(experts=3, out=32, inner=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    data = torch.randint(0, 256, (experts, out, inner // 2), dtype=torch.uint8, generator=g)
    scales = (torch.rand(experts, out, inner // 16, generator=g) * 2 + 0.01).to(torch.float8_e4m3fn)
    global_scale = torch.rand(experts, generator=g) * 1e-2 + 1e-3
    return FrozenExpertBank("nvfp4", data, scales, global_scale)


def test_the_loaded_parameter_passes_and_another_checkpoint_is_refused():
    bank = _nvfp4_bank()
    loaded = _dequantize_as_loaded(bank, torch.bfloat16).transpose(1, 2).contiguous()
    _verify_release_matches(bank, loaded, "layer 0 gate_up_proj")
    other = _dequantize_as_loaded(_nvfp4_bank(seed=1), torch.bfloat16).transpose(1, 2).contiguous()
    with pytest.raises(ValueError, match="differs from the loaded parameter"):
        _verify_release_matches(bank, other, "layer 0 gate_up_proj")
