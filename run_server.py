"""Start the Sentinel inference server.

Usage:
    python run_server.py
    python run_server.py --port 8000 --host 127.0.0.1

This file is also the entry point of the packaged backend (packaging/sentinel_backend.spec).
A packaged program is its own Python interpreter, so Python's multiprocessing re-executes it
whenever a library needs a helper process. Nothing heavy may therefore happen at import time
here: see _serve_multiprocessing_helper().
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

_TRACKER = re.compile(r'from multiprocessing\.resource_tracker import main;\s*main\((\d+)\)')


def _serve_multiprocessing_helper(argv=None, frozen=None) -> None:
    """In the packaged program, run a multiprocessing helper when that is what was asked for,
    then exit. A no-op for a normal start and for a run from source.

    Python starts its helpers by running `sys.executable` again:
        <exe> -B -S -I -c "from multiprocessing.resource_tracker import main;main(9)"   (macOS, Linux)
        <exe> --multiprocessing-fork ...                                              (a spawned worker)
    In a packaged build `sys.executable` is this program. Without this function such a call fell
    through to the server start-up: it opened the clinic database, set up logging (which asks for
    a resource tracker of its own) and died on the unknown arguments, so every helper started the
    next one, for ever, also after the application had been closed. Found on 2026-11-30 in the
    macOS installer built with Python 3.11.

    Whatever the request, a helper call never reaches the server code: an unknown one exits with
    status 2."""
    argv = sys.argv if argv is None else argv
    frozen = getattr(sys, 'frozen', False) if frozen is None else frozen
    if not frozen:
        return
    import multiprocessing
    multiprocessing.freeze_support()                 # spawned workers; PyInstaller's hook may also take the trackers
    args = argv[1:]
    if '-c' in args:
        i = args.index('-c')
        code = args[i + 1] if i + 1 < len(args) else ''
        m = _TRACKER.fullmatch(code.strip())
        if m:
            from multiprocessing.resource_tracker import main as tracker_main
            tracker_main(int(m.group(1)))
            sys.exit(0)
        sys.exit(2)                                   # not a general-purpose interpreter
    if any(a.startswith('--multiprocessing-fork') for a in args):
        sys.exit(2)                                   # freeze_support() above did not take it: never start a server


def main():
    _serve_multiprocessing_helper()

    if '--print-fingerprint' in sys.argv:
        # Used by the desktop app's setup wizard / license activation (works in the
        # PyInstaller bundle too, where there is no `python -m src.utils.license`).
        from src.utils.license import get_machine_id
        print(get_machine_id())
        sys.exit(0)
    if '--print-fingerprint-sources' in sys.argv:
        # Names only (hostname, cpu, machine_guid ...), never the values: what the fingerprint
        # of this machine is built from. Used by the installer smoke test and by support.
        from src.utils.license import fingerprint_sources
        print(','.join(fingerprint_sources()))
        sys.exit(0)
    if '--reset-admin-password' in sys.argv:
        # Local recovery when nobody can sign in as an administrator any more. Run on the clinic
        # PC itself, with the application closed, as the Windows user who runs the application
        # (same data folder). The oldest administrator account gets a new one-time password,
        # printed once here and never stored in readable form; the audit log records the recovery.
        # Only the account module is imported: no server start, no model load.
        #
        # The data folder belongs to one Windows user. Run from another account (an elevated
        # PowerShell of a different user) or with another SENTINEL_DATA_DIR, there is no database
        # to recover: say so and change nothing, instead of creating an empty one and reporting
        # success while the clinic's own database stays as it was.
        from src.utils.paths import DATA_DIR, DB_PATH
        if not DB_PATH.is_file():
            print('=' * 70)
            print('  NOTHING RECOVERED: no SIAA database in this data folder')
            print(f'  data folder: {DATA_DIR}')
            print('  Run this command as the Windows user who uses the application, on the')
            print('  PC where it is installed. Nothing was created or changed.')
            print('=' * 70, flush=True)
            sys.exit(2)
        from src.utils.auth import AuthManager
        username, one_time = AuthManager().recover_admin()
        print('=' * 70)
        print('  ADMINISTRATOR ACCESS RECOVERED (one-time password)')
        print(f'  data folder: {DATA_DIR}')
        print(f'  username: {username}')
        print(f'  password: {one_time}')
        print('  Sign in and choose a new password. The audit log records this recovery.')
        print('=' * 70, flush=True)
        sys.exit(0)

    import argparse
    parser = argparse.ArgumentParser(description="Sentinel — Inference Server")
    parser.add_argument("--port", "-p", type=int, default=8000, help="Server port")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    args = parser.parse_args()

    # Imported here, after the arguments are known to be a server start: the import itself opens
    # the database and creates the first administrator. (The packaging tool also follows this
    # import to bundle the server.)
    import src.inference.server  # noqa: F401

    print("=" * 60)
    print("  Sentinel Medical AI — Inference Server")
    print(f"  Running on http://{args.host}:{args.port}")
    print(f"  API docs: http://{args.host}:{args.port}/docs")
    print("=" * 60)

    import uvicorn
    uvicorn.run(
        "src.inference.server:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
