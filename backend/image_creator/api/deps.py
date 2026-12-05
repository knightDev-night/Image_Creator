"""Shared API dependencies: DB session, authentication, pagination."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_session
from ..errors import APIError
from ..security import verify_api_key

_bearer = HTTPBearer(auto_error=False, description="Image_Creator API key: `Authorization: Bearer ic_...`")

SessionDep = Annotated[Session, Depends(get_session)]


def require_api_key(
    session: SessionDep,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    if not get_settings().require_auth:
        return "auth-disabled"
    if creds is None or creds.scheme.lower() != "bearer" or not creds.credentials:
        raise APIError(401, "unauthorized", "Missing API key. Send 'Authorization: Bearer <IMAGE_CREATOR_API_KEY>'.")
    key = verify_api_key(session, creds.credentials)
    if key is None:
        raise APIError(401, "unauthorized", "Invalid or revoked API key.")
    return key.id


AuthDep = Depends(require_api_key)


class Pagination:
    def __init__(
        self,
        limit: Annotated[int, Query(ge=1, le=100, description="Page size")] = 20,
        offset: Annotated[int, Query(ge=0, description="Items to skip")] = 0,
    ) -> None:
        self.limit = limit
        self.offset = offset


PageDep = Annotated[Pagination, Depends()]
