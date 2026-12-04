"""API-key authentication.

The gateway accepts a bearer key on the ``Authorization`` header and maps it to an
identity. The identity is the rate-limit bucket and the label on every metric, so
one tenant's traffic can be measured and throttled apart from another's.

Keys live in the environment (GATEWAY_API_KEYS), never in the tree. An empty key
set means the gateway is running open, which is fine for a laptop but is refused
by the readiness probe in production via ``require_auth_configured``.
"""

from __future__ import annotations

import hmac
from typing import Dict, Optional


class AuthError(Exception):
    """Raised when a request presents no key or a key we do not recognise."""


def extract_bearer(authorization: Optional[str]) -> Optional[str]:
    """Pull the token out of an ``Authorization: Bearer <token>`` header.

    Returns ``None`` when the header is missing or malformed. OpenAI clients send
    exactly this header, so a GLM-5.2 caller needs no special configuration.
    """
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def identify(token: Optional[str], api_keys: Dict[str, str]) -> str:
    """Return the identity for a token, or raise :class:`AuthError`.

    The comparison is constant-time against each configured key so a caller cannot
    learn a valid key by timing the rejection. The set of keys is small, so the
    linear scan is not a concern.
    """
    if not token:
        raise AuthError("missing bearer token")
    for key, identity in api_keys.items():
        if hmac.compare_digest(token, key):
            return identity
    raise AuthError("unknown api key")


def require_auth_configured(api_keys: Dict[str, str]) -> bool:
    """True when at least one key is configured.

    The readiness probe uses this so a production pod does not report ready while
    accepting anonymous traffic.
    """
    return len(api_keys) > 0
