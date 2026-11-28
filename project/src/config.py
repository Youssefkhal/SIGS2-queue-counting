"""Configuration loading.

Configs are YAML because the plan fixes `configs/*.yaml` as the interface, but
the pipeline must also run where PyYAML is absent (the verifier machine has
numpy and Pillow only). So: use PyYAML when importable, otherwise fall back to
a deliberately small parser that covers exactly the subset used here —
nested maps, lists of scalars, quoted strings, booleans, numbers, comments.

Anything outside that subset is an error rather than a silent misread.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:  # Colab and any normal install
    import yaml as _yaml
except Exception:  # pragma: no cover - exercised on the bare verifier machine
    _yaml = None


class ConfigError(ValueError):
    pass


def _strip_inline_comment(text: str) -> str:
    """Remove a trailing ``# comment`` that is outside quotes.

    PyYAML does this; the fallback must match it or a commented value parses as
    a string (e.g. ``0.25  # low on purpose``). A '#' only starts a comment when
    it is at the start of the scalar or follows whitespace.
    """
    quote = None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1].isspace()):
            return text[:i].rstrip()
    return text.rstrip()


def _scalar(text: str) -> Any:
    t = _strip_inline_comment(text).strip()
    if not t:
        return None
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        return t[1:-1]
    low = t.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        pass
    if t.startswith("[") and t.endswith("]"):
        return [_scalar(p) for p in _split_inline(t[1:-1])]
    return t


def _split_inline(body: str) -> list[str]:
    """Split an inline list on top-level commas, respecting nested brackets/quotes."""
    parts, buf, depth, quote = [], [], 0, None
    for ch in body:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch in "[{":
            depth += 1
            buf.append(ch)
        elif ch in "]}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p != ""]


def _mini_yaml(text: str) -> dict:
    lines = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise ConfigError(f"line {lineno}: tabs are not valid YAML indentation")
        lines.append((len(raw) - len(raw.lstrip(" ")), raw.strip(), lineno))

    pos = 0
    total = len(lines)

    def parse_block(indent: int):
        nonlocal pos
        if pos >= total:
            return {}
        if lines[pos][1].startswith("- "):
            out_list = []
            while pos < total and lines[pos][0] == indent and lines[pos][1].startswith("- "):
                out_list.append(_scalar(lines[pos][1][2:]))
                pos += 1
            return out_list

        out: dict = {}
        while pos < total and lines[pos][0] == indent and not lines[pos][1].startswith("- "):
            _, content, lineno = lines[pos]
            key, sep, rest = content.partition(":")
            if not sep:
                raise ConfigError(f"line {lineno}: expected 'key: value', got {content!r}")
            key, rest = key.strip(), rest.strip()
            pos += 1
            if rest:
                out[key] = _scalar(rest)
            elif pos < total and lines[pos][0] > indent:
                out[key] = parse_block(lines[pos][0])
            else:
                out[key] = None
        return out

    if not lines:
        return {}
    result = parse_block(lines[0][0])
    if pos != total:
        raise ConfigError(f"line {lines[pos][2]}: unexpected indentation")
    return result if isinstance(result, dict) else {"items": result}


def load_yaml(path: str | Path) -> dict:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if _yaml is not None:
        data = _yaml.safe_load(text)
        return data or {}
    return _mini_yaml(text)


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_any(path: str | Path) -> dict:
    p = Path(path)
    return load_json(p) if p.suffix.lower() == ".json" else load_yaml(p)


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
