"""PR title and body for the CI checks.

The runner prints `env:` values into the job log, so a workflow must not put the PR title or
body in `env:`. Instead the checks read them from the event payload file that GitHub writes at
`$GITHUB_EVENT_PATH`. The `PR_TITLE` / `PR_BODY` environment variables stay as the local and
test fallback and take precedence when they are set.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path


def pr_text(environ: Mapping[str, str], env_key: str, field: str) -> str:
    """`environ[env_key]` if set, else `pull_request.<field>` from the event file, else "".

    A null field (an empty PR body) is "". An unreadable or malformed event file raises
    ValueError: a check must fail closed rather than treat unreadable text as clean.
    """
    if env_key in environ:
        return environ[env_key]
    event_path = environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        return ""
    try:
        event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read the event file {event_path}: {exc}") from exc
    if not isinstance(event, dict):
        raise ValueError(f"the event file {event_path} is not a JSON object")
    pull_request = event.get("pull_request")
    if pull_request is None:
        return ""
    if not isinstance(pull_request, dict):
        raise ValueError(f"pull_request in {event_path} is not an object")
    value = pull_request.get(field)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"pull_request.{field} in {event_path} is not a string")
    return value
