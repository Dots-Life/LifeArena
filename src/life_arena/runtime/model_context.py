"""Per-trial model routing without modifying process-global environment."""

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar

MODEL_POLICY_UNSET = object()
_policy = ContextVar("life_model_policy", default=MODEL_POLICY_UNSET)
_route = ContextVar("life_model_route", default=None)


def current_model_policy():
    value = _policy.get()
    if value is not MODEL_POLICY_UNSET:
        return value
    # Compatibility for frozen host-relay jobs; new plans carry their policy.
    raw = os.environ.get("LIFE_AGENT_MODEL_POLICY")
    return json.loads(raw) if raw else None


@contextmanager
def model_policy_scope(policy, route=None):
    token = _policy.set(policy)
    route_token = _route.set(route)
    try:
        yield
    finally:
        _policy.reset(token)
        _route.reset(route_token)


def current_model_route():
    return _route.get()
