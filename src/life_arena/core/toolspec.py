"""Tool definitions shared by the reference agent and local dispatch.

The toolset fingerprint identifies the exact schema exposed to the model.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable

# A tool handler receives the decoded arguments plus a context object and
# returns a JSON-serializable observation.
Handler = Callable[..., Any]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler = field(compare=False, repr=False, default=None)  # type: ignore[assignment]
    #: Tools that mutate the project; used to decide when to re-persist state.
    mutates: bool = False
    #: Tools whose observation carries images the harness must fetch.
    returns_images: bool = False

    def as_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class Toolset:
    """An ordered, name-unique collection of tools."""

    def __init__(self, specs: list[ToolSpec]):
        seen: set[str] = set()
        for s in specs:
            if s.name in seen:
                raise ValueError(f"duplicate tool name: {s.name}")
            seen.add(s.name)
        self._specs = list(specs)

    def __iter__(self):
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: object) -> bool:
        return any(s.name == name for s in self._specs)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self._specs]

    def get(self, name: str) -> ToolSpec:
        for s in self._specs:
            if s.name == name:
                return s
        raise KeyError(name)

    def as_openai_tools(self) -> list[dict[str, Any]]:
        return [s.as_openai_tool() for s in self._specs]

    def subset(self, names: list[str]) -> Toolset:
        """Build a profile (e.g. Setting A vs Setting B) from this toolset."""
        return Toolset([self.get(n) for n in names])

    def fingerprint(self) -> str:
        """Stable hash of the exact action space exposed to the model.

        Two trials with different fingerprints are not comparable, no matter
        how identical the rest of the configuration looks.
        """
        payload = json.dumps(self.as_openai_tools(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]
