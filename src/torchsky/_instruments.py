"""The table of instruments, ``_data/instruments.toml``, and the formulas in it."""

from __future__ import annotations

import ast
import operator
import tomllib
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

Entry = Mapping[str, Any]

_LINES = """like match files images none absent unit jansky area data background variance blank
electrons linear spoil fine doubt grow filter filters band frame corner time
pointing_error gain_error blur""".split()
_BLUR = "url tables fine error between turned profile radius".split()
_OPERATIONS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def entries(more: Path | None = None) -> dict[str, Entry]:
    """The entries of torchsky and of the file ``more``, by their names. An entry of the
    file takes the place of one of torchsky with its name."""
    found = dict(_library())
    if more is not None:
        with more.open("rb") as file:
            found |= tomllib.load(file)
    whole = {name: _whole(name, found) for name in found}
    for name, entry in whole.items():
        _check(name, entry)
    return whole


@lru_cache(maxsize=1)
def _library() -> dict[str, Entry]:
    with (Path(__file__).parent / "_data" / "instruments.toml").open("rb") as file:
        return tomllib.load(file)


def _whole(name: str, found: Mapping[str, Entry], *after: str) -> Entry:
    """An entry with the lines of the one that it is ``like``."""
    if name not in found or name in after:
        raise ValueError(f"{after[-1]} is like {name}, which the table does not have")
    entry = found[name]
    if "like" not in entry:
        return entry
    return {**_whole(entry["like"], found, *after, name), **entry}


def _check(name: str, entry: Entry) -> None:
    """Refuse a line that means nothing, and an entry without one that it needs."""
    strange = [k for k in entry if k not in _LINES]
    strange += [f"blur.{k}" for k in entry.get("blur", {}) if k not in _BLUR]
    if strange:
        raise ValueError(f"{name} has the unknown line {strange[0]}")
    if "match" not in entry:  # only others are like it
        return
    need = ["images", "filters", "band"]
    if "data" not in entry.get("images", {}):
        need.append("data")
    if "variance" not in entry:
        need += ["electrons", "blank"] if "background" in entry else ["electrons"]
    if missing := [k for k in need if k not in entry]:
        raise ValueError(f"{name} does not say {missing[0]}")


def band(entry: Entry, name: str) -> str:
    """How torchsky calls a filter of an instrument."""
    said = entry["band"]
    return said[name] if isinstance(said, Mapping) else said.format(filter=name)


def bands(entry: Entry) -> dict[str, tuple[float, float]]:
    """Pivot wavelength and width, in micron, of the bands of an instrument."""
    if "band" not in entry:  # only others are like it
        return {}
    return {
        band(entry, name): (float(pivot), float(width))
        for name, (pivot, width) in entry.get("filters", {}).items()
    }


def passbands() -> dict[str, tuple[float, float]]:
    """Pivot wavelength and width, in micron, of the bands of all instruments of torchsky."""
    return {k: v for entry in entries().values() for k, v in bands(entry).items()}


def value(formula: str | float, look: Callable[[str], Any]) -> Any:
    """What a formula comes to, such as ``"1e-6 * FLXSCALE"``. ``look`` gives what its names
    stand for. It knows numbers, names, brackets and ``+ - * / **``, and runs no code."""

    def of(node: ast.expr) -> Any:
        match node:
            case ast.Constant(value=int() | float() as number):
                return number
            case ast.Name(id=name):
                return look(name)
            case ast.UnaryOp(op=ast.USub(), operand=inner):
                return -of(inner)
            case ast.BinOp(left=a, op=op, right=b) if type(op) in _OPERATIONS:
                return _OPERATIONS[type(op)](of(a), of(b))
        raise ValueError(f"no formula of numbers, words and + - * / **: {formula}")

    return of(ast.parse(str(formula), mode="eval").body)
