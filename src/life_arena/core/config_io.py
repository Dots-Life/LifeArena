"""YAML 是标准配置格式；保留历史 JSON 配置读取。记录/manifest 仍使用 JSON。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


class _ConfigLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    # 合并 anchor 后允许显式覆盖；同一层重复书写的键必须报错。
    seen = set()
    for key_node, _ in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            continue
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in seen:
                raise ValueError(f"duplicate config key: {key}")
            seen.add(key)
        except TypeError:
            raise ValueError("config keys must be scalar values") from None
    loader.flatten_mapping(node)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_ConfigLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_mapping(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            value = yaml.load(raw, Loader=_ConfigLoader)
        except yaml.YAMLError as error:
            mark = getattr(error, "problem_mark", None)
            location = f" at line {mark.line + 1}" if mark else ""
            raise ValueError(f"invalid YAML config {path.name}{location}") from None
    else:
        value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"config {path.name} must be a mapping")
    return value


def write_yaml(path: str | Path, value: dict) -> None:
    Path(path).write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")
