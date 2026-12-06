from image_creator.cli import ensure_local_key, local_key_file, main
from image_creator.db import get_sessionmaker
from image_creator.security import revoke_api_key


def test_local_key_is_reused_and_replaced_when_revoked(client, capsys):
    local_key_file().unlink(missing_ok=True)
    assert main(["keys", "local"]) == 0
    first = capsys.readouterr().out.strip()
    assert first.startswith("ic_") and local_key_file().read_text(encoding="utf-8") == first
    assert client.get("/api/v1/models", headers={"Authorization": f"Bearer {first}"}).status_code == 200

    # Same key on every start, so the browser stays signed in.
    assert ensure_local_key() == first

    # A revoked launcher key is replaced, not reused.
    with get_sessionmaker()() as s:
        revoke_api_key(s, first[:10])
    second = ensure_local_key()
    assert second != first and second.startswith("ic_")
    assert client.get("/api/v1/models", headers={"Authorization": f"Bearer {first}"}).status_code == 401
    assert client.get("/api/v1/models", headers={"Authorization": f"Bearer {second}"}).status_code == 200
