"""packaging/ci_status.py: the pure parts of the tool that follows a GitHub build without `gh`.

No network and no sign-in here: the helpers are fed the shapes the GitHub API returns.
"""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ci_status", REPO / "packaging" / "ci_status.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)

RUNS = [
    {"id": 30, "head_branch": "main", "event": "workflow_dispatch"},
    {"id": 20, "head_branch": "v1.1.0-rc1", "event": "push"},
    {"id": 10, "head_branch": "v1.0.0-rc6", "event": "push"},
]


def test_pick_run_by_id_by_tag_or_newest():
    assert ci.pick_run(RUNS)["id"] == 30
    assert ci.pick_run(RUNS, tag="v1.1.0-rc1")["id"] == 20
    assert ci.pick_run(RUNS, run_id=10)["id"] == 10
    assert ci.pick_run(RUNS, run_id=99) is None
    assert ci.pick_run(RUNS, tag="v9") is None
    assert ci.pick_run([]) is None


def test_failed_steps_lists_only_jobs_that_did_not_succeed():
    jobs = [
        {"name": "tests", "conclusion": "success", "steps": [{"name": "pytest", "conclusion": "success"}]},
        {"name": "windows", "conclusion": "failure",
         "steps": [{"name": "Freeze backend", "conclusion": "success"}, {"name": "Restore model", "conclusion": "failure"}]},
        {"name": "macos", "conclusion": "cancelled", "steps": []},
        {"name": "queued", "conclusion": None, "steps": []},
    ]
    out = ci.failed_steps(jobs)
    assert [(j["name"], [s["name"] for s in steps]) for j, steps in out] == [("windows", ["Restore model"]), ("macos", [])]


LOG = "\n".join([
    "2031-01-05T10:00:00.1234567Z ##[group]Run actions/checkout@v4",
    "2031-01-05T10:00:01.0000000Z checkout line",
    "2031-01-05T10:00:02.0000000Z ##[group]Run \"$PYTHON\" -m pytest -q -m \"not slow\"",
    "2031-01-05T10:00:03.0000000Z shell: /usr/bin/bash -e {0}",
    "2031-01-05T10:00:04.0000000Z FAILED tests/test_x.py::test_y - assert 1 == 2",
    "2031-01-05T10:00:05.9000000Z 1 failed, 9 passed in 3.21s",
    "2031-01-05T10:00:06.0000000Z ##[group]Run actions/setup-node@v4",
    "2031-01-05T10:00:07.0000000Z node line",
])


def test_step_log_cuts_one_step_by_its_times_and_drops_timestamps():
    lines = ci.step_log(LOG, "2031-01-05T10:00:02Z", "2031-01-05T10:00:05Z")
    assert lines[0] == '##[group]Run "$PYTHON" -m pytest -q -m "not slow"'
    assert lines[-1] == "1 failed, 9 passed in 3.21s"
    assert "FAILED tests/test_x.py::test_y - assert 1 == 2" in lines and len(lines) == 4
    # without the step's times: the whole log, still without timestamps
    whole = ci.step_log(LOG)
    assert len(whole) == 8 and not any(ln[:4] == "2031" for ln in whole)


def test_select_lines_filters_then_keeps_the_tail():
    lines = [f"line {i}" for i in range(10)] + ["FAILED a", "ERROR b"]
    assert ci.select_lines(lines, r"^(FAILED|ERROR)", 5) == ["FAILED a", "ERROR b"]
    assert ci.select_lines(lines, None, 3) == ["line 9", "FAILED a", "ERROR b"]
    assert len(ci.select_lines(lines, None, 0)) == 12


def test_error_notes_keep_the_reason_and_drop_runner_housekeeping():
    notes = ci.error_notes([
        {"annotation_level": "warning", "title": "", "message": "Node.js 20 is deprecated."},
        {"annotation_level": "failure", "title": "", "message": "Process completed with exit code 1."},
        {"annotation_level": "failure", "title": "Validated model bundle",
         "message": "token rejected (HTTP 401)\nrenew MODEL_BUNDLE_TOKEN"},
        {"annotation_level": "warning", "title": "Unsigned installer", "message": "WIN_CSC_LINK secret not set"},
        {"annotation_level": "notice", "title": "Clinic flavour", "message": "built without the model"},
    ])
    assert notes == [
        "failure: Validated model bundle: token rejected (HTTP 401) renew MODEL_BUNDLE_TOKEN",
        "warning: Unsigned installer: WIN_CSC_LINK secret not set",
    ]
    assert ci.error_notes(None) == []


def test_the_credential_is_never_sent_to_the_download_host(monkeypatch):
    """A log, an artifact or a release asset is answered with a redirect to a signed URL on another
    host: the request for that URL must not carry the Authorization header."""
    import urllib.error

    client = ci.Client("OWNER/NAME", token="secret-test-token-9000")
    seen = {}

    def fake_open(req, timeout=None):
        seen["auth"] = req.get_header("Authorization")
        raise urllib.error.HTTPError(req.full_url, 302, "Found", {"Location": "https://downloads.invalid/signed"}, None)

    monkeypatch.setattr(client._no_redirect, "open", fake_open)
    follow = client.follow_once("/repos/OWNER/NAME/actions/jobs/1/logs")
    assert seen["auth"] == "Bearer secret-test-token-9000"                 # to api.github.com only
    assert follow.full_url == "https://downloads.invalid/signed"
    assert follow.get_header("Authorization") is None
    assert "secret-test-token-9000" not in str(follow.header_items())


def test_status_needs_no_sign_in(monkeypatch, capsys):
    """`status` works on a machine without any stored credential."""
    monkeypatch.setattr(ci, "_publish_module", lambda: pytest.fail("status must not look for a credential"))
    monkeypatch.setattr(ci.Client, "json", lambda self, path, method="GET", body=None: (
        {"workflow_runs": RUNS} if path.endswith("runs?per_page=30") else {"jobs": []}))
    assert ci.main(["status"]) in (1, 2)
    assert "run 30" in capsys.readouterr().out


def test_job_lines_show_the_step_in_progress():
    jobs = [{"name": "tests", "status": "completed", "conclusion": "success", "steps": []},
            {"name": "windows", "status": "in_progress", "conclusion": None,
             "steps": [{"name": "Freeze backend", "status": "completed"}, {"name": "Smoke-test", "status": "in_progress"}]}]
    assert ci.job_lines(jobs) == {"tests": "completed/success", "windows": "in_progress/None Smoke-test"}


def test_watch_prints_changes_once_and_ends_with_the_runs_conclusion(monkeypatch, capsys):
    polls = iter([
        ("in_progress", None, [{"name": "tests", "status": "in_progress", "conclusion": None, "steps": []}]),
        ("in_progress", None, [{"name": "tests", "status": "in_progress", "conclusion": None, "steps": []}]),
        ("completed", "failure", [{"id": 7, "name": "tests", "status": "completed", "conclusion": "failure", "steps": []}]),
    ])
    state = {}

    def fake_json(self, path, method="GET", body=None):
        if path.endswith("runs?per_page=30"):
            return {"workflow_runs": RUNS}
        if "/check-runs/" in path:
            return [{"annotation_level": "failure", "title": "Unit tests", "message": "2 failed"}]
        if path.endswith("/actions/runs/30"):
            state["poll"] = next(polls, state.get("poll"))
            return {"status": state["poll"][0], "conclusion": state["poll"][1]}
        return {"jobs": state["poll"][2]}

    monkeypatch.setattr(ci.Client, "json", fake_json)
    monkeypatch.setattr("time.sleep", lambda s: None)
    client = ci.Client("OWNER/NAME", token="t")
    import argparse
    assert ci.cmd_watch(client, argparse.Namespace(run=None, tag=None, every=1, hours=1.0)) == 1
    out = capsys.readouterr().out
    assert out.count("tests: in_progress/None") == 1            # an unchanged poll prints nothing
    assert "run 30 completed: failure" in out and "failure: Unit tests: 2 failed" in out


def test_split_ranges_cover_the_file_exactly_once():
    assert ci.split_ranges(10, 3) == [(0, 3), (4, 7), (8, 9)]
    assert ci.split_ranges(5, 12) == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]
    assert ci.split_ranges(0, 4) == []
    size = 644_245_094
    ranges = ci.split_ranges(size, 12)
    assert ranges[0][0] == 0 and ranges[-1][1] == size - 1 and len(ranges) == 12
    assert all(b[0] == a[1] + 1 for a, b in zip(ranges, ranges[1:]))


def test_download_in_parts_joins_the_pieces_and_retries_a_failed_one(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 400                       # 102,400 bytes
    client = ci.Client("OWNER/NAME", token="secret-test-token-9000")
    calls = {"n": 0, "auth_seen_by_store": False}

    def fake_follow(path, accept="application/vnd.github+json"):
        import urllib.request
        return urllib.request.Request("https://downloads.invalid/signed")

    class _Resp:
        def __init__(self, data): self.status, self._data, self._pos = 206, data, 0
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n):
            chunk = self._data[self._pos:self._pos + n]; self._pos += len(chunk); return chunk

    class _Opener:
        def open(self, req, timeout=None):
            calls["n"] += 1
            calls["auth_seen_by_store"] |= req.get_header("Authorization") is not None
            first, last = (int(x) for x in req.get_header("Range").split("=")[1].split("-"))
            if calls["n"] == 2:                               # one piece breaks once
                raise OSError("synthetic network failure")
            return _Resp(payload[first:last + 1])

    monkeypatch.setattr(client, "follow_once", fake_follow)
    monkeypatch.setattr(ci.urllib.request, "build_opener", lambda *a: _Opener())
    target = tmp_path / "installer.zip"
    ci.download_in_parts(client, "/repos/OWNER/NAME/actions/artifacts/1/zip", target, len(payload), connections=4)
    assert target.read_bytes() == payload
    assert calls["n"] == 5 and calls["auth_seen_by_store"] is False
    assert list(tmp_path.glob("*.part*")) == []
