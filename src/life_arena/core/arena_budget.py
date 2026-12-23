"""The execution budget every arena task runs under.

These values are the defaults used by the evaluator. Everything that can import
Python imports them from here. The task templates and the YAML configs cannot,
so ``tests/test_release_numbers.py`` asserts they carry the same values: change
one without the other and the suite fails.
"""

from __future__ import annotations

#: Wall clock per task, the number README.md quotes as "6 hours per task".
HOURS_PER_TASK = 6
WALL_CLOCK_SEC = HOURS_PER_TASK * 3600

#: Output tokens per turn, quoted as "32K max output tokens per turn".
OUTPUT_TOKENS_PER_TURN = 32_000

#: Sandbox size per task, quoted as "8 vCPUs / 64 GiB RAM".
SANDBOX_CPUS = 8
SANDBOX_MEMORY_MB = 64 * 1024

#: One tool call above the wall clock; harbor's own kills sit above that.
TOOL_TIMEOUT_SEC = 600
AGENT_KILL_SEC = WALL_CLOCK_SEC + TOOL_TIMEOUT_SEC
SIDE_KILL_SEC = WALL_CLOCK_SEC + 2 * TOOL_TIMEOUT_SEC
