"""The sandbox's network allowlist, in one place.

Both the thing that configures the sandbox and the thing that tells the model
what it can reach read this. Keeping two hand-written copies is how a prompt
ends up promising access that the policy denies -- the same class of bug as a
probe reporting dimensions the file does not have, and it costs the entrant
that believes us.
"""

from __future__ import annotations

import os

#: Grouped so the system prompt can explain *why* each group is open, rather
#: than dumping a host list at the model.
ALLOWED_HOSTS: dict[str, tuple[str, ...]] = {
    "python packages": ("pypi.org", "files.pythonhosted.org", "*.pythonhosted.org"),
    "node packages": ("registry.npmjs.org", "*.npmjs.org"),
    "system packages": ("deb.debian.org", "security.debian.org", "*.debian.org"),
    "model weights": (
        "huggingface.co", "*.huggingface.co", "hf.co", "*.hf.co",
        "*.xethub.hf.co", "openaipublic.azureedge.net",
    ),
}

#: Nothing is currently withheld. The prompt test asserts anything listed here
#: has really left the prose too, so a host removed from the policy cannot go
#: on being promised.
REMOVED_HOSTS: tuple[str, ...] = ()


#: Backends that accept an egress policy and do not apply it. None of the
#: shipped ones do: E2B filters by hostname and Harbor's Docker backend fails
#: rather than run without the policy. Kept here rather than next to the
#: backend table because this module is what the prompt reads, and the prompt
#: is where an unenforced policy turns into a lie; a backend added later that
#: cannot enforce egress belongs here, and a test pins these names against the
#: backend table so the two cannot drift.
UNENFORCED_BACKENDS: frozenset[str] = frozenset()


def is_enforced(backend: str | None = None) -> bool:
    """Whether the sandbox actually blocks anything not on the allowlist.

    ``backend`` is passed explicitly by anything that knows which sandbox *this
    battle* runs on, which is now a per-battle choice rather than a property of
    the deployment. The environment variable remains the fallback: the
    reference harness builds its prompt inside the ``harbor run`` subprocess,
    where there is no argument to pass and ``ARENA_SANDBOX`` is set for exactly
    that reason.
    """
    name = (backend or os.environ.get("ARENA_SANDBOX", "e2b")).lower()
    return name not in UNENFORCED_BACKENDS


def describe_reach(backend: str | None = None) -> str:
    """What the model should be told it can reach, per backend.

    When the policy is not enforced the allowlist is still worth printing --
    it is the set of hosts the task guarantees are up -- but calling it a
    restriction would hand an advantage to whichever entrant disbelieves us.
    An entrant that trusts "nothing else does" stays off HuggingFace while one
    that probes finds it open, and the gap that opens between them is not
    editing skill.
    """
    if is_enforced(backend):
        head = (
            "Network: outbound traffic is blocked except to these hosts, so "
            "installing packages works and nothing else does."
        )
    else:
        head = (
            "Network: nothing is blocked -- this sandbox can reach the whole "
            "internet. These hosts are the ones the task guarantees are "
            "reachable."
        )
    return f"{head}\n{describe()}"


def flat() -> tuple[str, ...]:
    return tuple(h for hosts in ALLOWED_HOSTS.values() for h in hosts)


def describe() -> str:
    """The allowlist as the model should read it."""
    lines = []
    for purpose, hosts in ALLOWED_HOSTS.items():
        lines.append(f"  {purpose}: {', '.join(hosts)}")
    return "\n".join(lines)
