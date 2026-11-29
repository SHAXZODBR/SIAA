#!/usr/bin/env python3
"""Follow an installer build on GitHub Actions from the build Mac, without the `gh` tool.

    python packaging/ci_status.py status                 # newest run: jobs, steps and error notes
    python packaging/ci_status.py status --tag v1.1.0    # the run of one tag
    python packaging/ci_status.py watch                  # follow the newest run until it ends (signed in)
    python packaging/ci_status.py logs                   # failed steps of the newest run: log tail
    python packaging/ci_status.py logs --run 123 --grep "FAILED|Error" --tail 80
    python packaging/ci_status.py dispatch --clinic      # start the clinic-flavour build (no model inside)
    python packaging/ci_status.py artifacts              # installers a run kept as artifacts (clinic flavour, 1 day)
    python packaging/ci_status.py artifacts --run 123 --download ~/sentinel_installers
    python packaging/ci_status.py assets --tag v1.1.0    # installers attached to the tag's DRAFT release
    python packaging/ci_status.py assets --tag v1.1.0 --download ~/sentinel_installers

`status` uses the public API and needs no sign-in (GitHub allows 60 such calls an hour: add `--auth`
to use the sign-in instead). `watch`, `logs`, `dispatch`, `artifacts --download` and `assets` need one: the
same github.com credential `git push` uses, read from git's credential helper (macOS keychain) the
way packaging/publish_model_bundle.py reads it. The credential is never printed, is sent to
api.github.com only, and is dropped on the cross-host redirect GitHub answers a download with.

Draft-release installers CONTAIN THE VALIDATED MODEL: download them only to a private folder,
never publish the draft (docs/release_runbook_en.md).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = 'SHAXZODBR/SIAA'
WORKFLOW_FILE = 'build-windows.yml'
API = 'https://api.github.com'


def _publish_module():
    """packaging/ is not a package: load publish_model_bundle by path for resolve_token / scrub."""
    spec = importlib.util.spec_from_file_location('publish_model_bundle', HERE / 'publish_model_bundle.py')
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):         # noqa: D401 - never follow: we re-issue without auth
        return None


class Client:
    def __init__(self, repo: str, token: str = ''):
        self.repo = repo
        self.token = token
        self._plain = urllib.request.build_opener()
        self._no_redirect = urllib.request.build_opener(_NoRedirect)

    def _headers(self, accept: str = 'application/vnd.github+json') -> dict[str, str]:
        h = {'Accept': accept, 'User-Agent': 'sentinel-ci-status', 'X-GitHub-Api-Version': '2022-11-28'}
        if self.token:
            h['Authorization'] = f'Bearer {self.token}'
        return h

    def json(self, path: str, method: str = 'GET', body: Optional[dict] = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f'{API}{path}', data=data, method=method, headers=self._headers())
        with self._plain.open(req, timeout=60) as r:
            raw = r.read()
        return json.loads(raw) if raw else None

    def follow_once(self, path: str, accept: str = 'application/vnd.github+json') -> urllib.request.Request:
        """GET an API URL that answers with a redirect to a signed download URL and return a request
        for that URL WITHOUT the Authorization header (it belongs to api.github.com only)."""
        req = urllib.request.Request(f'{API}{path}', headers=self._headers(accept))
        try:
            with self._no_redirect.open(req, timeout=60) as r:
                raise RuntimeError(f'expected a redirect, got HTTP {r.status}')
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308):
                raise
            location = e.headers.get('Location')
            if not location:
                raise RuntimeError('redirect without a Location header') from None
            return urllib.request.Request(location, headers={'User-Agent': 'sentinel-ci-status'})

    def text(self, path: str) -> str:
        with self._plain.open(self.follow_once(path), timeout=120) as r:
            return r.read().decode('utf-8', 'replace')


# ---------------------------------------------------------------- pure helpers (tested)

def pick_run(runs: list[dict], run_id: Optional[int] = None, tag: Optional[str] = None) -> Optional[dict]:
    """The run to look at: by id, else the newest run of `tag`, else the newest run."""
    if run_id is not None:
        return next((r for r in runs if int(r.get('id', 0)) == int(run_id)), None)
    if tag:
        return next((r for r in runs if r.get('head_branch') == tag), None)
    return runs[0] if runs else None


def failed_steps(jobs: list[dict]) -> list[tuple[dict, list[dict]]]:
    """[(job, [failed step, ...])] for every job that did not succeed."""
    out = []
    for j in jobs:
        if j.get('conclusion') in ('failure', 'timed_out', 'cancelled'):
            out.append((j, [s for s in j.get('steps', []) if s.get('conclusion') == 'failure']))
    return out


_TS = re.compile(r'^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})[\d.]*Z ')


def step_log(log: str, started_at: Optional[str] = None, completed_at: Optional[str] = None) -> list[str]:
    """Lines of one step from a job log, chosen by time: every log line starts with a timestamp and
    the jobs API gives each step's start and end (to the second). Without both times the whole
    log is returned. Timestamps are removed from the lines."""
    lo, hi = (started_at or '')[:19], (completed_at or '')[:19]
    out = []
    for line in log.splitlines():
        m = _TS.match(line)
        if lo and hi and m and not (lo <= m.group(1) <= hi):
            continue
        out.append(_TS.sub('', line))
    return out


def select_lines(lines: list[str], pattern: Optional[str], tail: int) -> list[str]:
    if pattern:
        rx = re.compile(pattern)
        lines = [ln for ln in lines if rx.search(ln)]
    return lines[-tail:] if tail and tail > 0 else lines


# ---------------------------------------------------------------- commands

def _runs(client: Client) -> list[dict]:
    return (client.json(f'/repos/{client.repo}/actions/runs?per_page=30') or {}).get('workflow_runs', [])


def _jobs(client: Client, run_id: int) -> list[dict]:
    return (client.json(f'/repos/{client.repo}/actions/runs/{run_id}/jobs?per_page=50') or {}).get('jobs', [])


def error_notes(annotations: list[dict]) -> list[str]:
    """The lines worth reading from a job's annotations: every failure and titled warning, without
    the runner's own housekeeping notes. The scripts of this repository write their reason there
    (`::error title=...::...`), so this is usually the whole diagnosis."""
    out = []
    for a in annotations or []:
        level, title, message = a.get('annotation_level'), (a.get('title') or '').strip(), (a.get('message') or '').strip()
        if level == 'failure' and message.startswith('Process completed with exit code'):
            continue
        if level == 'failure' or (level == 'warning' and title):
            out.append(f"{level}: {title + ': ' if title else ''}{' '.join(message.split())}")
    return out


def cmd_status(client: Client, args) -> int:
    run = pick_run(_runs(client), args.run, args.tag)
    if not run:
        print('no matching run')
        return 1
    print(f"run {run['id']}  {run.get('head_branch')}  {run.get('event')}  "
          f"{run.get('status')}/{run.get('conclusion')}  started {run.get('created_at')}")
    for j in _jobs(client, run['id']):
        print(f"  {j['name']}: {j.get('status')}/{j.get('conclusion')}")
        for s in j.get('steps', []):
            if s.get('conclusion') not in ('success', 'skipped') or s.get('status') != 'completed':
                print(f"      {s.get('number'):>2} {s.get('name')}: {s.get('status')}/{s.get('conclusion')}")
        if j.get('status') == 'completed':
            try:
                notes = error_notes(client.json(f"/repos/{client.repo}/check-runs/{j['id']}/annotations"))
            except Exception:                                         # the notes are a convenience only
                notes = []
            for note in notes:
                print(f"      {note}")
    return 0 if run.get('conclusion') == 'success' else (2 if run.get('status') != 'completed' else 1)


def job_lines(jobs: list[dict]) -> dict[str, str]:
    """{job name: 'status/conclusion  step in progress'}: what `watch` compares between two polls."""
    out = {}
    for j in jobs:
        step = next((s.get('name', '') for s in j.get('steps', []) if s.get('status') == 'in_progress'), '')
        out[j.get('name', '?')] = f"{j.get('status')}/{j.get('conclusion')} {step}".strip()
    return out


def cmd_watch(client: Client, args) -> int:
    """Print every change of a run until it completes. Exit 0 on success, 1 on failure."""
    import time
    run = pick_run(_runs(client), args.run, args.tag)
    if not run:
        print('no matching run')
        return 1
    seen: dict[str, str] = {}
    deadline = time.time() + args.hours * 3600
    while time.time() < deadline:
        try:
            current = client.json(f"/repos/{client.repo}/actions/runs/{run['id']}")
            jobs = _jobs(client, run['id'])
        except Exception as e:                                   # a network hiccup: wait and ask again
            print(f"[{time.strftime('%H:%M:%S')}] poll failed: {type(e).__name__}", flush=True)
            time.sleep(args.every)
            continue
        for name, line in job_lines(jobs).items():
            if seen.get(name) != line:
                seen[name] = line
                print(f"[{time.strftime('%H:%M:%S')}] {name}: {line}", flush=True)
        if current.get('status') == 'completed':
            print(f"run {run['id']} completed: {current.get('conclusion')}", flush=True)
            cmd_status(client, argparse.Namespace(run=run['id'], tag=None))
            return 0 if current.get('conclusion') == 'success' else 1
        time.sleep(args.every)
    print('gave up waiting')
    return 2


def split_ranges(size: int, parts: int) -> list[tuple[int, int]]:
    """[(first byte, last byte)] covering 0..size-1 in at most `parts` nearly equal pieces."""
    if size <= 0:
        return []
    parts = max(1, min(int(parts), size))
    step = -(-size // parts)                                   # ceiling division
    return [(start, min(start + step, size) - 1) for start in range(0, size, step)]


def download_in_parts(client: Client, api_path: str, target: Path, size: int, connections: int = 12,
                      accept: str = 'application/vnd.github+json') -> None:
    """Fetch one large file over several connections and join the pieces.

    GitHub's artifact and release storage can be slow per connection (measured: about 50 KB/s
    from Tashkent), and the signed address it redirects to must be used within a minute. Every
    piece therefore asks api.github.com for its own fresh address (the sign-in goes there only),
    and a piece that fails is asked for again, up to five times."""
    from concurrent.futures import ThreadPoolExecutor

    ranges = split_ranges(size, connections)
    tmp = [target.with_name(f'{target.name}.part{i:03d}') for i in range(len(ranges))]

    def fetch(i: int) -> None:
        first, last = ranges[i]
        want = last - first + 1
        if tmp[i].is_file() and tmp[i].stat().st_size == want:
            return
        problem: Optional[Exception] = None
        for _ in range(5):
            try:
                req = client.follow_once(api_path, accept=accept)
                req.add_header('Range', f'bytes={first}-{last}')
                with urllib.request.build_opener().open(req, timeout=120) as r, open(tmp[i], 'wb') as f:
                    if r.status != 206:
                        raise RuntimeError(f'the store ignored the range request (HTTP {r.status})')
                    while chunk := r.read(1 << 18):
                        f.write(chunk)
                if tmp[i].stat().st_size == want:
                    return
                problem = RuntimeError(f'piece {i}: {tmp[i].stat().st_size} of {want} bytes')
            except Exception as e:
                problem = e
        raise RuntimeError(f'piece {i} failed five times: {type(problem).__name__}')

    with ThreadPoolExecutor(max_workers=len(ranges) or 1) as pool:
        list(pool.map(fetch, range(len(ranges))))
    with open(target, 'wb') as out:
        for part in tmp:
            with open(part, 'rb') as f:
                while chunk := f.read(1 << 20):
                    out.write(chunk)
    if target.stat().st_size != size:
        raise RuntimeError(f'{target.name}: {target.stat().st_size} bytes written, {size} expected')
    for part in tmp:
        part.unlink()


def cmd_artifacts(client: Client, args) -> int:
    run = pick_run(_runs(client), args.run, args.tag)
    if not run:
        print('no matching run')
        return 1
    arts = (client.json(f"/repos/{client.repo}/actions/runs/{run['id']}/artifacts?per_page=50") or {}).get('artifacts', [])
    print(f"run {run['id']}  {run.get('head_branch')}: {len(arts)} artifact(s)")
    for a in arts:
        state = 'EXPIRED' if a.get('expired') else f"expires {a.get('expires_at')}"
        print(f"  {a['name']}  {a.get('size_in_bytes', 0) / 1048576:.0f} MB  {state}")
    if not args.download:
        return 0 if arts else 1
    dest = Path(args.download).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    for a in arts:
        if a.get('expired'):
            continue
        target = dest / f"{a['name']}.zip"
        if target.is_file() and target.stat().st_size == a.get('size_in_bytes'):
            print(f'  already there: {target}')
            continue
        download_in_parts(client, f"/repos/{client.repo}/actions/artifacts/{a['id']}/zip", target,
                          int(a.get('size_in_bytes') or 0), args.connections)
        print(f'  saved {target} ({target.stat().st_size / 1048576:.0f} MB)', flush=True)
    return 0


def cmd_logs(client: Client, args) -> int:
    run = pick_run(_runs(client), args.run, args.tag)
    if not run:
        print('no matching run')
        return 1
    failures = failed_steps(_jobs(client, run['id']))
    if not failures:
        print(f"run {run['id']}: no failed job")
        return 0
    for job, steps in failures:
        log = client.text(f"/repos/{client.repo}/actions/jobs/{job['id']}/logs")
        for step in (steps or [{}]):
            print(f"===== {job['name']} :: {step.get('name') or '(whole job)'} =====")
            for ln in select_lines(step_log(log, step.get('started_at'), step.get('completed_at')), args.grep, args.tail):
                print(ln)
    return 1


def cmd_dispatch(client: Client, args) -> int:
    include = not args.clinic
    client.json(f'/repos/{client.repo}/actions/workflows/{WORKFLOW_FILE}/dispatches', method='POST',
                body={'ref': args.ref, 'inputs': {'include_validated_model': 'true' if include else 'false'}})
    flavour = 'full (model inside, not uploaded from a branch)' if include else 'clinic (no validated model inside)'
    print(f"started '{WORKFLOW_FILE}' on {args.ref}: {flavour}")
    return 0


def cmd_assets(client: Client, args) -> int:
    releases = client.json(f'/repos/{client.repo}/releases?per_page=30') or []
    rel = next((r for r in releases if r.get('tag_name') == args.tag), None)
    if not rel:
        print(f'no release (draft or published) for tag {args.tag}')
        return 1
    print(f"release {args.tag}: {'DRAFT' if rel.get('draft') else 'PUBLISHED'}  assets: {len(rel.get('assets', []))}")
    for a in rel.get('assets', []):
        print(f"  {a['name']}  {a['size'] / 1048576:.0f} MB  {a.get('state')}")
    if not args.download:
        return 0
    dest = Path(args.download).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    for a in rel.get('assets', []):
        target = dest / a['name']
        req = client.follow_once(f"/repos/{client.repo}/releases/assets/{a['id']}", accept='application/octet-stream')
        with urllib.request.build_opener().open(req, timeout=600) as r, open(target, 'wb') as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        print(f'  saved {target} ({target.stat().st_size / 1048576:.0f} MB)')
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--repo', default=DEFAULT_REPO, help='OWNER/NAME (default: %(default)s)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('status', 'watch', 'logs'):
        p = sub.add_parser(name)
        p.add_argument('--run', type=int, default=None)
        p.add_argument('--tag', default=None)
        if name == 'status':
            p.add_argument('--auth', action='store_true', help='use the stored sign-in (5,000 calls an hour instead of 60)')
        if name == 'watch':
            p.add_argument('--every', type=int, default=90, help='seconds between two polls (default 90)')
            p.add_argument('--hours', type=float, default=4.0, help='give up after this long (default 4)')
        if name == 'logs':
            p.add_argument('--grep', default=None, help='keep only lines matching this regular expression')
            p.add_argument('--tail', type=int, default=120, help='last N lines per failed step (0 = all)')
    p = sub.add_parser('dispatch')
    p.add_argument('--ref', default='main', help='branch or tag to build (default: main)')
    p.add_argument('--clinic', action='store_true',
                   help='clinic flavour: installer WITHOUT the validated model (artifact kept for 1 day)')
    p = sub.add_parser('artifacts')
    p.add_argument('--run', type=int, default=None)
    p.add_argument('--tag', default=None)
    p.add_argument('--download', default=None, help='folder to save the artifact zip files into')
    p.add_argument('--connections', type=int, default=12, help='parallel connections per file (default 12)')
    p = sub.add_parser('assets')
    p.add_argument('--tag', required=True)
    p.add_argument('--download', default=None, help='folder to save the installers into (they contain the model)')
    args = ap.parse_args(argv)

    token = ''
    scrub = lambda text, _token: text                                    # noqa: E731
    public = (args.cmd == 'status' and not args.auth) or (args.cmd == 'artifacts' and not args.download)
    if not public:
        pub = _publish_module()
        token, source = pub.resolve_token()
        scrub = pub.scrub
        if not token:
            print('no github.com sign-in found (git credential fill returned nothing): sign in with git first',
                  file=sys.stderr)
            return 3
        print(f'sign-in: {source}', file=sys.stderr)
    client = Client(args.repo, token)
    try:
        return {'status': cmd_status, 'watch': cmd_watch, 'logs': cmd_logs, 'dispatch': cmd_dispatch,
                'assets': cmd_assets, 'artifacts': cmd_artifacts}[args.cmd](client, args)
    except urllib.error.HTTPError as e:
        print(scrub(f'GitHub answered HTTP {e.code} for {e.url}: {e.reason}', token), file=sys.stderr)
        return 4
    except Exception as e:                                               # never leak the credential in a traceback
        print(scrub(f'{type(e).__name__}: {e}', token), file=sys.stderr)
        return 4


if __name__ == '__main__':
    sys.exit(main())
