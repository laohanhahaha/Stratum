"""Zero-dependency strict YAML subset parser and serializer for declarative expert profile manifests."""

from __future__ import annotations

from typing import Any


def _split_flow_items(text: str) -> list[str]:
    """Split comma-separated flow items while respecting single/double quotes and nested brackets."""
    items: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    depth = 0
    for ch in text:
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in ("{", "["):
            depth += 1
            buf.append(ch)
        elif ch in ("}", "]"):
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                items.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _strip_comment(line: str) -> str:
    quote: str | None = None
    for idx, ch in enumerate(line):
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val or val in ("null", "~"):
        return None
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        inner = val[1:-1]
        if val[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
        else:
            inner = inner.replace("''", "'")
        return inner
    if val == "true":
        return True
    if val == "false":
        return False
    if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
        return int(val)
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_flow_items(inner)]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        mapping: dict[str, Any] = {}
        for part in _split_flow_items(inner):
            if ":" not in part:
                raise ValueError(f"Invalid inline mapping item in YAML: {part!r}")
            k, _, v = part.partition(":")
            key = str(_parse_scalar(k.strip()))
            mapping[key] = _parse_scalar(v.strip())
        return mapping
    return val


def parse_profile_yaml(raw_text: str) -> dict[str, Any]:
    """Parse a declarative `profile.yaml` manifest into a plain Python dictionary."""
    result: dict[str, Any] = {}
    lines = raw_text.splitlines()
    idx = 0
    total = len(lines)

    while idx < total:
        cleaned = _strip_comment(lines[idx])
        if not cleaned.strip():
            idx += 1
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if indent != 0:
            raise ValueError(f"Unexpected indentation at line {idx + 1}: {lines[idx]!r}")
        if ":" not in cleaned:
            raise ValueError(f"Expected 'key: value' at line {idx + 1}: {lines[idx]!r}")
        key, _, rest = cleaned.partition(":")
        key = key.strip()
        val_str = rest.strip()
        if not key:
            raise ValueError(f"Empty key at line {idx + 1}")
        if val_str:
            result[key] = _parse_scalar(val_str)
            idx += 1
            continue

        # Block value (list or nested mapping) on following indented lines.
        idx += 1
        items: list[Any] = []
        nested_map: dict[str, Any] = {}
        block_kind: str | None = None

        while idx < total:
            sub = _strip_comment(lines[idx])
            if not sub.strip():
                idx += 1
                continue
            sub_indent = len(sub) - len(sub.lstrip(" "))
            if sub_indent == 0:
                break
            stripped = sub.strip()
            if stripped.startswith("- "):
                if block_kind == "map":
                    raise ValueError(f"Mixed list/map block at line {idx + 1}")
                block_kind = "list"
                item_text = stripped[2:].strip()
                if item_text.startswith("{") and item_text.endswith("}"):
                    items.append(_parse_scalar(item_text))
                    idx += 1
                elif ":" in item_text and not (item_text.startswith(("'", '"'))):
                    # Multi-line dict list item: `- kind: skill\n  id: foo`
                    k2, _, v2 = item_text.partition(":")
                    entry: dict[str, Any] = {k2.strip(): _parse_scalar(v2.strip())}
                    idx += 1
                    while idx < total:
                        cont = _strip_comment(lines[idx])
                        if not cont.strip():
                            idx += 1
                            continue
                        c_indent = len(cont) - len(cont.lstrip(" "))
                        c_strip = cont.strip()
                        if c_indent <= sub_indent or c_strip.startswith("- "):
                            break
                        if ":" not in c_strip:
                            raise ValueError(f"Expected 'key: value' inside list item at line {idx + 1}")
                        ck, _, cv = c_strip.partition(":")
                        entry[ck.strip()] = _parse_scalar(cv.strip())
                        idx += 1
                    items.append(entry)
                else:
                    items.append(_parse_scalar(item_text))
                    idx += 1
            else:
                if block_kind == "list":
                    raise ValueError(f"Mixed list/map block at line {idx + 1}")
                block_kind = "map"
                if ":" not in stripped:
                    raise ValueError(f"Expected 'key: value' at line {idx + 1}")
                mk, _, mv = stripped.partition(":")
                nested_map[mk.strip()] = _parse_scalar(mv.strip())
                idx += 1

        result[key] = items if block_kind != "map" else nested_map

    return result


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    text = str(value)
    needs_quote = (
        not text
        or text.strip() != text
        or any(ch in text for ch in (":", "#", ",", "{", "}", "[", "]", "<", ">", "'", '"', "\n"))
        or text in ("true", "false", "null", "~")
    )
    if not needs_quote:
        return text
    escaped = text.replace("'", "''")
    return f"'{escaped}'"


def dump_profile_yaml(data: dict[str, Any]) -> str:
    """Serialize a validated expert manifest dict into clean, human-readable YAML."""
    lines: list[str] = []
    ordered_keys = (
        "schema_version",
        "id",
        "name",
        "version",
        "description",
        "icon",
        "tags",
        "instructions",
        "activation",
        "deliverables",
        "dependencies",
    )
    seen: set[str] = set()
    for key in [*ordered_keys, *data.keys()]:
        if key in seen or key not in data:
            continue
        seen.add(key)
        val = data[key]
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            if not val:
                lines.append(f"{key}: []")
                continue
            if all(isinstance(item, dict) for item in val):
                lines.append(f"{key}:")
                for item in val:
                    pairs = ", ".join(f"{k}: {_yaml_scalar(v)}" for k, v in item.items() if v is not None)
                    lines.append(f"  - {{{pairs}}}")
            elif key == "tags":
                rendered = ", ".join(_yaml_scalar(item) for item in val)
                lines.append(f"{key}: [{rendered}]")
            else:
                lines.append(f"{key}:")
                for item in val:
                    lines.append(f"  - {_yaml_scalar(item)}")
        else:
            lines.append(f"{key}: {_yaml_scalar(val)}")
    return "\n".join(lines) + "\n"
