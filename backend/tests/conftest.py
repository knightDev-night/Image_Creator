import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="image_creator_test_"))
os.environ["IMAGE_CREATOR_DATA_DIR"] = str(_TMP)
os.environ["IMAGE_CREATOR_RUNTIME"] = "demo"
os.environ["IMAGE_CREATOR_REQUIRE_AUTH"] = "true"
os.environ["IMAGE_CREATOR_DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["IMAGE_CREATOR_MIN_FREE_DISK_GB"] = "0.1"

from fastapi.testclient import TestClient  # noqa: E402

from image_creator.db import get_sessionmaker  # noqa: E402
from image_creator.main import create_app  # noqa: E402
from image_creator.security import create_api_key  # noqa: E402


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(create_app())


@pytest.fixture(scope="session")
def auth(client: TestClient) -> dict[str, str]:
    with get_sessionmaker()() as s:
        _, plaintext = create_api_key(s, "tests")
    return {"Authorization": f"Bearer {plaintext}"}


@pytest.fixture(scope="session")
def worker():
    from image_creator.worker.runner import Worker

    w = Worker()
    w._beat()
    return w


def run_pending(worker) -> None:
    from image_creator.db import session_scope
    from image_creator.services.jobs import claim_next_job

    while True:
        with session_scope() as s:
            job = claim_next_job(s, worker.worker_id)
            ids = (job.id, job.kind) if job else None
        if ids is None:
            return
        worker._run_job(*ids)
