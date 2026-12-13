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
