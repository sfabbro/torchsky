"""The run-time C kernel cache loads only what the current user built."""

from __future__ import annotations

import os
import stat
import warnings
from pathlib import Path

import pytest

from torchsky import _native_kernels as _native

posix_only = pytest.mark.skipif(
    not hasattr(os, "getuid"), reason="ownership checks need user ids"
)


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _other_user(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every file in the test look as if another user owned it."""
    real = os.getuid()
    monkeypatch.setattr(_native.os, "getuid", lambda: real + 1)


@posix_only
def test_a_new_cache_is_for_its_owner_alone(tmp_path):
    cache = tmp_path / "cache"
    _native._trust_cache(cache)
    assert cache.is_dir() and _mode(cache) & 0o077 == 0


@posix_only
def test_a_cache_others_may_write_is_narrowed_to_its_owner(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    cache.chmod(0o777)
    _native._trust_cache(cache)
    assert _mode(cache) & (stat.S_IWGRP | stat.S_IWOTH) == 0


@posix_only
def test_a_cache_of_another_user_is_refused(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    _other_user(monkeypatch)
    with pytest.raises(RuntimeError, match="belongs to user"):
        _native._trust_cache(cache)


@posix_only
def test_a_linked_cache_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "cache"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(RuntimeError, match="not a directory"):
        _native._trust_cache(link)


@posix_only
def test_only_an_own_file_that_no_one_else_may_write_is_loaded(monkeypatch, tmp_path):
    missing = tmp_path / "missing.so"
    assert not _native._cached(missing)
    own = tmp_path / "own.so"
    own.write_bytes(b"\0")
    own.chmod(0o700)
    assert _native._cached(own)
    writable = tmp_path / "writable.so"
    writable.write_bytes(b"\0")
    writable.chmod(0o666)
    with pytest.raises(RuntimeError, match="refusing"):
        _native._cached(writable)
    link = tmp_path / "link.so"
    link.symlink_to(own)
    with pytest.raises(RuntimeError, match="not a regular file"):
        _native._cached(link)
    _other_user(monkeypatch)
    with pytest.raises(RuntimeError, match="another user"):
        _native._cached(own)


@posix_only
def test_a_planted_kernel_is_never_loaded(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    compiler = "/no/such/cc-torchsky"
    monkeypatch.setattr(_native, "_compiler", lambda: compiler)
    planted = _native._target(cache, "band", compiler)
    planted.write_bytes(b"not a library")
    planted.chmod(0o666)
    loaded: list[str] = []
    monkeypatch.setattr(_native.ctypes, "CDLL", lambda path: loaded.append(path))
    monkeypatch.setenv("TORCHSKY_NATIVE", "1")
    monkeypatch.setenv("TORCHSKY_NATIVE_CACHE", str(cache))
    monkeypatch.setattr(_native, "_state", {})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _native.library("band") is None
    assert loaded == []
    assert any("refusing" in str(w.message) for w in caught)


@posix_only
@pytest.mark.skipif(_native._compiler() is None, reason="no C compiler")
def test_a_built_kernel_is_owner_only_and_reused(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    monkeypatch.setenv("TORCHSKY_NATIVE", "1")
    monkeypatch.setenv("TORCHSKY_NATIVE_CACHE", str(cache))
    monkeypatch.setattr(_native, "_state", {})
    assert _native.library("band") is not None
    compiler = _native._compiler()
    assert compiler is not None
    target = _native._target(cache, "band", compiler)
    assert _mode(cache) & 0o077 == 0 and _mode(target) & 0o077 == 0

    def no_compile(*args, **kwargs):
        raise AssertionError("a cached kernel was compiled again")

    monkeypatch.setattr(_native.subprocess, "run", no_compile)
    assert _native._build("band") == target
