"""Prove that two trials differed only by model.

The arena's minimum success criterion is not "both produced a video" -- it is
"nothing except the model was different". That is a diff, and a diff should be
mechanical, not eyeballed.

    .venv/bin/python scripts/compare_runs.py jobs/run-a jobs/run-b

Exits non-zero if anything other than the model id differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

#: Keys allowed to differ between two comparable trials. Endpoint and
#: credential-variable selection are transport/auth mechanics attached to the
#: model provider; neither is visible to the agent or sandbox.
ALLOWED_TO_DIFFER = {
    "model",
    "model_exact_id",
    "model_config.api_base",
    "model_config.api_key_env",
    "model_config.transport",
}


def _load_trajectory(job_dir: Path) -> tuple[Path, dict[str, Any]]:
    matches = sorted(job_dir.glob("*/agent/trajectory.json"))
    if not matches:
        raise SystemExit(f"no trajectory.json under {job_dir}")
    if len(matches) > 1:
        raise SystemExit(
            f"{job_dir} holds {len(matches)} trials; compare single-trial jobs "
            "or point at the trial directories directly"
        )
    return matches[0], json.loads(matches[0].read_text(encoding="utf-8"))


def manifest_of(traj: dict[str, Any]) -> dict[str, Any]:
    extra = traj.get("extra") or {}
    agent = traj.get("agent") or {}
    flat: dict[str, Any] = {
        "agent_name": agent.get("name"),
        "reference_agent_version": extra.get("reference_agent_version"),
        "system_prompt_version": extra.get("system_prompt_version"),
        "tool_schema_fingerprint": extra.get("tool_schema_fingerprint"),
        "tool_names": ",".join(extra.get("tool_names") or []),
        "model": agent.get("model_name"),
    }
    for k, v in (extra.get("budget") or {}).items():
        flat[f"budget.{k}"] = v
    for k, v in (extra.get("model_config") or {}).items():
        # model id lives under "model"; the rest of the config must match.
        flat[f"model_config.{k}"] = v
    return flat


def rewards_of(job_dir: Path) -> dict[str, Any]:
    for candidate in sorted(job_dir.glob("*/verifier/reward.json")):
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    args = ap.parse_args()

    (_, ta), (_, tb) = _load_trajectory(args.a), _load_trajectory(args.b)
    ma, mb = manifest_of(ta), manifest_of(tb)

    keys = sorted(set(ma) | set(mb))
    diffs = [k for k in keys if ma.get(k) != mb.get(k)]
    offending = [k for k in diffs if k not in ALLOWED_TO_DIFFER
                 and not k.startswith("model_config.model")]

    print(f"A: {args.a}   model={ma.get('model')}")
    print(f"B: {args.b}   model={mb.get('model')}")
    print()
    if not diffs:
        print("!! identical manifests including the model -- is this the same run twice?")
    for k in diffs:
        mark = "  " if k in ALLOWED_TO_DIFFER or k.startswith("model_config.model") else "!!"
        print(f"{mark} {k}\n     A = {ma.get(k)!r}\n     B = {mb.get(k)!r}")

    print("\n--- verifier ---")
    ra, rb = rewards_of(args.a), rewards_of(args.b)
    for k in sorted(set(ra) | set(rb)):
        print(f"  {k:26s} A={ra.get(k)}  B={rb.get(k)}")

    print("\n--- effort ---")
    for label, t in (("A", ta), ("B", tb)):
        fm = t.get("final_metrics") or {}
        print(f"  {label}: steps={fm.get('total_steps')} "
              f"in={fm.get('total_prompt_tokens')} out={fm.get('total_completion_tokens')} "
              f"stop={ (t.get('notes') or '')[:60] !r}")

    if offending:
        print(f"\nFAIL: {len(offending)} field(s) differ that must not: {offending}")
        return 1
    print("\nOK: the only difference is the model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
