"""Image_Creator API keys.

Keys look like ``ic_<random>``. Only an HMAC-SHA256 hash (optionally peppered with
IMAGE_CREATOR_API_KEY_PEPPER) is stored; the plaintext is shown exactly once at creation.
Keys have 256 bits of entropy, so a fast keyed hash is appropriate (no password stretching needed).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import get_settings
from .orm import ApiKey

KEY_PREFIX = "ic_"


def hash_key(plaintext: str) -> str:
    pepper = get_settings().api_key_pepper.encode()
    return hmac.new(pepper or b"image-creator", plaintext.encode(), hashlib.sha256).hexdigest()


def create_api_key(session: Session, name: str) -> tuple[ApiKey, str]:
    plaintext = KEY_PREFIX + secrets.token_urlsafe(32)
    key = ApiKey(name=name.strip()[:100] or "unnamed", prefix=plaintext[:10], key_hash=hash_key(plaintext))
    session.add(key)
    session.commit()
    return key, plaintext


def verify_api_key(session: Session, plaintext: str) -> ApiKey | None:
    if not plaintext.startswith(KEY_PREFIX) or len(plaintext) > 200:
        return None
    digest = hash_key(plaintext)
    key = session.scalar(select(ApiKey).where(ApiKey.key_hash == digest))
    if key is None or key.revoked_at is not None:
        return None
    # Constant-time compare as defence in depth (lookup is by hash already).
    if not hmac.compare_digest(key.key_hash, digest):
        return None
    key.last_used_at = datetime.now(UTC)
    session.commit()
    return key


def revoke_api_key(session: Session, key_id_or_prefix: str) -> ApiKey | None:
    key = session.get(ApiKey, key_id_or_prefix) or session.scalar(
        select(ApiKey).where(ApiKey.prefix == key_id_or_prefix)
    )
    if key and key.revoked_at is None:
        key.revoked_at = datetime.now(UTC)
        session.commit()
    return key
