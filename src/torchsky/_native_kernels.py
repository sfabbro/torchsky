"""Opt-in C kernels compiled at run time with the system compiler.

With ``TORCHSKY_NATIVE=1`` in the environment, :func:`library` compiles a C
source from ``cpp_src/runtime`` on its first use, with the compiler named by
``CC`` or the first of ``cc``, ``gcc``, ``clang`` on the path, and loads it
with :mod:`ctypes`. The shared object is cached by the source's and the
command's hash in ``TORCHSKY_NATIVE_CACHE`` (default: a per-user directory
under the system temporary directory) and written atomically, so concurrent
processes share one build. A cached object is loaded into the process, so the
cache must be a directory of the current user's that no one else may write,
and a cached kernel a regular file of theirs that no one else may write;
otherwise the kernel is refused (on systems without user ids, such as Windows,
whose temporary directory is per user, these checks are skipped). The kernels
take plain pointers and release the
GIL, so :func:`parallel_rows` splits a call's rows over
``torch.get_num_threads()`` threads.

These kernels serve installs without torchsky's compiled extension (the
setuptools form a sibling project installs from source). Each one mirrors a
torch function that stays the reference and the fallback: without the
variable, without a source or a compiler, or after a failed build the caller
gets ``None`` and runs the torch code; a failure is reported once a process
with a ``RuntimeWarning``.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import tempfile
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

__all__ = ["library", "native_enabled", "parallel_rows"]

_SOURCES = Path(__file__).parent / "cpp_src" / "runtime"
# The kernels read no floating-point exception flags; without
# -fno-trapping-math GCC leaves their selects as branches on AVX2 and does not
# vectorise the loops that hold them. No contraction: every CPU gives one sum.
_FLAGS = (
    "-O3",
    "-std=c11",
    "-fPIC",
    "-shared",
    "-ffp-contract=off",
    "-fno-trapping-math",
)
_state: dict[str, ctypes.CDLL | None] = {}
_pool: dict[int, ThreadPoolExecutor] = {}
if hasattr(os, "register_at_fork"):
    # A forked child has none of the parent's threads: it starts new pools.
    os.register_at_fork(after_in_child=_pool.clear)


def native_enabled() -> bool:
    """Whether ``TORCHSKY_NATIVE=1`` asks for the run-time C kernels."""
    return os.environ.get("TORCHSKY_NATIVE", "0") == "1"


def _compiler() -> str | None:
    names = [os.environ["CC"]] if os.environ.get("CC") else ["cc", "gcc", "clang"]
    for name in names:
        path = shutil.which(name)
        if path is not None:
            return path
    return None


def _cache_dir() -> Path:
    root = os.environ.get("TORCHSKY_NATIVE_CACHE")
    if root:
        return Path(root)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(tempfile.gettempdir()) / f"torchsky-native-{uid}"


def _trust_cache(cache: Path) -> None:
    """Make ``cache`` a directory that only the current user can write, or refuse it.

    The default cache sits under the system temporary directory, where on a shared
    host another user could create it first, or plant a shared object in it, and
    have their code run in this process. The directory must not be a link, must
    belong to the current user, and is narrowed to its owner when group or others
    may write it. Files that are already in it are checked one by one before they
    are loaded (:func:`_cached`).
    """
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not hasattr(os, "getuid"):
        return
    info = os.lstat(cache)
    if not stat.S_ISDIR(info.st_mode):
        raise RuntimeError(
            f"native cache {cache} is not a directory (a link?); remove it or set "
            "TORCHSKY_NATIVE_CACHE to a directory of your own"
        )
    if info.st_uid != os.getuid():
        raise RuntimeError(
            f"native cache {cache} belongs to user {info.st_uid}, not to you; "
            "set TORCHSKY_NATIVE_CACHE to a directory of your own"
        )
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        os.chmod(cache, 0o700)


def _cached(target: Path) -> bool:
    """Whether ``target`` holds a kernel that is safe to load.

    ``False`` when there is no file, so it gets built. A file that another user
    owns, that group or others may write, or that is not a regular file is refused
    rather than replaced, so that the warning names it.
    """
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError(f"refusing {target}: not a regular file; remove it")
    if hasattr(os, "getuid") and (
        info.st_uid != os.getuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    ):
        raise RuntimeError(
            f"refusing {target}: it belongs to another user or others may write "
            "it; remove it"
        )
    return True


def _target(cache: Path, name: str, compiler: str) -> Path:
    """The cached object of ``cpp_src/runtime/<name>.c`` built by ``compiler``."""
    key = hashlib.sha256(
        b"\0".join(
            [
                (_SOURCES / f"{name}.c").read_bytes(),
                compiler.encode(),
                " ".join(_FLAGS).encode(),
                platform.machine().encode(),
            ]
        )
    ).hexdigest()[:16]
    return cache / f"{name}-{key}.so"


def _build(name: str) -> Path:
    source = _SOURCES / f"{name}.c"
    compiler = _compiler()
    if compiler is None:
        raise RuntimeError("no C compiler (CC, cc, gcc or clang) on the path")
    cache = _cache_dir()
    _trust_cache(cache)
    target = _target(cache, name, compiler)
    if _cached(target):
        return target
    fd, partial = tempfile.mkstemp(dir=cache, prefix=f".{name}-", suffix=".so")
    os.close(fd)
    try:
        done = subprocess.run(
            [compiler, *_FLAGS, str(source), "-o", partial, "-lm"],
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"{Path(compiler).name} failed: {done.stderr.strip()[:500]}"
            )
        # The compiler may leave the umask's mode; the cache keeps owner-only files.
        os.chmod(partial, 0o700)
        os.replace(partial, target)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    return target


def library(name: str) -> ctypes.CDLL | None:
    """The compiled ``cpp_src/runtime/<name>.c``, or ``None`` (see module)."""
    if not native_enabled():
        return None
    if name not in _state:
        try:
            _state[name] = ctypes.CDLL(str(_build(name)))
        except (OSError, RuntimeError) as exc:
            _state[name] = None
            warnings.warn(
                f"torchsky native kernel {name!r} unavailable ({exc}); "
                "running the torch code",
                RuntimeWarning,
                stacklevel=2,
            )
    return _state[name]


def parallel_rows(
    fn: Callable[[int, int], object], n_rows: int, *, grain: int = 2048
) -> None:
    """Call ``fn(r0, r1)`` on contiguous row ranges covering ``[0, n_rows)``.

    The ranges run on up to ``torch.get_num_threads()`` threads, at least
    ``grain`` rows each; ``fn`` must write only its own rows.
    """
    n_threads = max(1, min(torch.get_num_threads(), n_rows // grain))
    if n_threads == 1:
        fn(0, n_rows)
        return
    pool = _pool.get(n_threads)
    if pool is None:
        pool = _pool[n_threads] = ThreadPoolExecutor(n_threads)
    cuts = [n_rows * k // n_threads for k in range(n_threads + 1)]
    for future in [pool.submit(fn, r0, r1) for r0, r1 in zip(cuts, cuts[1:])]:
        future.result()
