"""The packaged backend is its own Python interpreter.

Python's multiprocessing starts its helper processes by running `sys.executable` again. In a
packaged build that is the backend itself, so the entry script must recognise such a call, run
the helper and exit. On 2026-11-30 the macOS installer built with Python 3.11 did not: every
helper call re-ran the server start-up (database, logging), logging asked for a helper of its
own, and the chain never ended, not even after the application was closed.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import run_server  # noqa: E402

TRACKER = ["sentinel-backend", "-B", "-S", "-I", "-c", "from multiprocessing.resource_tracker import main;main(9)"]


def test_a_run_from_source_is_never_treated_as_a_helper_call():
    assert run_server._serve_multiprocessing_helper(TRACKER, frozen=False) is None
    assert run_server._serve_multiprocessing_helper(["run_server.py", "--port", "8000"], frozen=False) is None


def test_a_normal_start_of_the_packaged_program_goes_on_to_the_server():
    for argv in (["sentinel-backend"], ["sentinel-backend", "--host", "127.0.0.1", "--port", "8000"],
                 ["sentinel-backend", "--print-fingerprint"]):
        assert run_server._serve_multiprocessing_helper(argv, frozen=True) is None


def test_the_resource_tracker_call_runs_the_tracker_and_exits(monkeypatch):
    import multiprocessing.resource_tracker as rt
    seen = []
    monkeypatch.setattr(rt, "main", lambda fd: seen.append(fd))
    with pytest.raises(SystemExit) as stop:
        run_server._serve_multiprocessing_helper(TRACKER, frozen=True)
    assert stop.value.code == 0 and seen == [9]


@pytest.mark.parametrize("argv", [
    ["sentinel-backend", "-c", "import os; os.system('echo never')"],
    ["sentinel-backend", "-B", "-S", "-I", "-c", "from multiprocessing.resource_tracker import main;main(9); import os"],
    ["sentinel-backend", "-c"],
    ["sentinel-backend", "--multiprocessing-fork", "tracker_fd=5", "pipe_handle=7"],
])
def test_any_other_helper_call_exits_without_running_it_or_the_server(argv, monkeypatch):
    import multiprocessing.resource_tracker as rt
    monkeypatch.setattr(rt, "main", lambda fd: pytest.fail("must not run"))
    with pytest.raises(SystemExit) as stop:
        run_server._serve_multiprocessing_helper(argv, frozen=True)
    assert stop.value.code == 2


def test_importing_the_entry_script_does_not_start_anything():
    """No database, no logging, no model code at import time: a helper call must be able to
    exit before any of it."""
    code = ("import sys; sys.argv = ['run_server.py']; import run_server; "
            "heavy = [m for m in sys.modules if m.startswith(('src.', 'torch', 'fastapi', 'uvicorn'))]; "
            "print('HEAVY=' + ','.join(heavy))")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    assert "HEAVY=\n" in out.stdout or out.stdout.strip().endswith("HEAVY="), out.stdout[-300:]


def test_main_checks_for_a_helper_call_before_anything_else():
    source = (REPO / "run_server.py").read_text(encoding="utf-8")
    body = source[source.index("def main():"):]
    assert body.index("_serve_multiprocessing_helper()") < body.index("--print-fingerprint") < body.index("import src.inference.server")
    top = source[:source.index("def _serve_multiprocessing_helper")]
    assert "import src" not in top and "from src" not in top


def test_both_installer_smoke_tests_refuse_a_backend_that_reruns_itself():
    sh = (REPO / "packaging" / "smoke_backend.sh").read_text(encoding="utf-8")
    ps = (REPO / "packaging" / "smoke_backend.ps1").read_text(encoding="utf-8")
    for text in (sh, ps):
        assert "Database initialized" in text and "expected 1" in text
        assert "still running after it was stopped" in text
        assert "unrecognized arguments" in text
    assert sh.index("the server start-up ran") < sh.rindex('echo "SMOKE OK"')
    assert ps.index("the server start-up ran") < ps.rindex("Write-Host 'SMOKE OK'")
