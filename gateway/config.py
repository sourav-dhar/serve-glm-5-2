"""Gateway configuration, read once from the environment.

Every knob the gateway has is here, and every one has a default so the app boots
without a full .env for local work. Nothing in this file holds a secret value; it
holds the names of the environment variables that do. See .env.example for the
full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List


def _split_csv(raw: str) -> List[str]:
    """Split a comma-separated env value, dropping blanks and surrounding space."""
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_api_keys(raw: str) -> Dict[str, str]:
    """Parse GATEWAY_API_KEYS into a {key: identity} map.

    The env format is a comma-separated list of ``key:identity`` pairs, for
    example ``sk-team-a:team-a,sk-team-b:team-b``. A bare key with no colon uses
    the key itself as the identity, which is fine for a single-tenant setup but
    means every caller shares one rate-limit bucket.
    """
    mapping: Dict[str, str] = {}
    for pair in _split_csv(raw):
        if ":" in pair:
            key, identity = pair.split(":", 1)
            key, identity = key.strip(), identity.strip()
        else:
            key = identity = pair
        if key:
            mapping[key] = identity or key
    return mapping


@dataclass(frozen=True)
class Config:
    """Immutable snapshot of the gateway's settings."""

    # Auth: which keys we accept, and the identity (rate-limit bucket) each maps to.
    api_keys: Dict[str, str] = field(default_factory=dict)

    # Upstream vLLM pools, in priority order. The gateway tries them in turn on
    # failure. The last, optional entry may be a hosted API of last resort.
    primary_pool: str = "http://localhost:8000"
    secondary_pool: str = ""
    hosted_fallback_url: str = ""
    hosted_fallback_key: str = ""

    # Admission control. Above max_inflight + max_queue the gateway sheds with a
    # clean 429 instead of queueing without bound. This is the single most
    # important defence against a cascade.
    max_inflight: int = 256
    max_queue: int = 64

    # Per-identity token bucket.
    rate_per_sec: float = 20.0
    rate_burst: int = 40

    # Upstream timeouts and bounded retries.
    connect_timeout: float = 5.0
    request_timeout: float = 120.0
    max_retries: int = 2

    @property
    def pools(self) -> List[str]:
        """Self-hosted pools in priority order, blanks removed."""
        return [p for p in (self.primary_pool, self.secondary_pool) if p]

    @property
    def has_hosted_fallback(self) -> bool:
        return bool(self.hosted_fallback_url)


def load_config() -> Config:
    """Build a :class:`Config` from the current environment."""
    return Config(
        api_keys=_parse_api_keys(os.environ.get("GATEWAY_API_KEYS", "")),
        primary_pool=os.environ.get("GATEWAY_PRIMARY_POOL", "http://localhost:8000"),
        secondary_pool=os.environ.get("GATEWAY_SECONDARY_POOL", ""),
        hosted_fallback_url=os.environ.get("GATEWAY_HOSTED_FALLBACK_URL", ""),
        hosted_fallback_key=os.environ.get("GATEWAY_HOSTED_FALLBACK_KEY", ""),
        max_inflight=int(os.environ.get("GATEWAY_MAX_INFLIGHT", "256")),
        max_queue=int(os.environ.get("GATEWAY_MAX_QUEUE", "64")),
        rate_per_sec=float(os.environ.get("GATEWAY_RATE_PER_SEC", "20")),
        rate_burst=int(os.environ.get("GATEWAY_RATE_BURST", "40")),
        connect_timeout=float(os.environ.get("GATEWAY_CONNECT_TIMEOUT", "5")),
        request_timeout=float(os.environ.get("GATEWAY_REQUEST_TIMEOUT", "120")),
        max_retries=int(os.environ.get("GATEWAY_MAX_RETRIES", "2")),
    )
