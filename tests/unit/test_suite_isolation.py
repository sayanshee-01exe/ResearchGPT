"""The default suite's data files are pinned to a temp dir (top of
tests/conftest.py) before anything imports the backend: backend.api opens
its checkpoint store at import and must never open the real checkpoints.db
or sessions.json, whatever the shell or a .env says."""

import os
import tempfile


def test_the_apps_data_files_are_in_the_suites_temp_dir():
    from backend import api

    temp = os.path.realpath(tempfile.gettempdir())
    for path in (api.checkpoints.target, str(api.SESSIONS_FILE)):
        real = os.path.realpath(path)
        assert real.startswith(temp + os.sep), path
        assert os.path.basename(os.path.dirname(real)).startswith("papeer-test-data-"), path
    assert os.path.basename(api.checkpoints.target) == "checkpoints.db"


def test_the_users_file_and_default_memory_db_are_in_temp_dirs():
    from backend import users
    from backend.memory import store

    temp = os.path.realpath(tempfile.gettempdir())
    for path in (users.USERS_FILE, os.environ["PAPEER_MEMORY_DB"], store.DB_PATH):
        assert os.path.realpath(path).startswith(temp + os.sep), path
    assert os.path.basename(os.path.dirname(os.path.realpath(users.USERS_FILE))).startswith("papeer-test-data-")


def test_qdrant_points_at_a_closed_loopback_port():
    from backend import vector_store

    assert os.environ["QDRANT_URL"] == "http://127.0.0.1:9"
    assert vector_store.qdrant_client._client.rest_uri == "http://127.0.0.1:9"


def test_an_outside_connection_is_blocked():
    import socket

    import pytest
    from pytest_socket import SocketConnectBlockedError

    with pytest.raises(SocketConnectBlockedError):
        socket.create_connection(("93.184.216.34", 443), timeout=1)  # never sent: refused before connect


def test_memory_code_uses_the_in_memory_qdrant_it_is_given(fake_backends):
    from backend.memory import vectors

    qdrant, emb = fake_backends
    assert vectors._client(None) is qdrant
    assert type(qdrant._client).__name__ == "QdrantLocal"  # in process, no server
    assert vectors.consolidation_embeddings is emb and vectors.recall_embeddings is emb
