"""
Push local source changes to the running Antioch session, bypassing source sync.

Why: with antioch-sim 0.6.21 on Windows, live source sync (and `antioch service cp`)
refuses any file edited after it was created, printing "not syncing ... while
they keep changing" or "A local file changed while it was copied". The SDK
compares a capture stamp from os.lstat() with a read-time stamp from os.fstat(),
and on Windows Python 3.12 their st_ctime differ (creation time vs metadata
change time), so such files never look settled. Only the snapshot taken by
`antioch session new` reaches the session. Remove this tool once the SDK is fixed.

    uv run python tools/push_to_session.py                 # every modified or new file git sees
    uv run python tools/push_to_session.py src/teleop      # only these paths
    uv run python tools/push_to_session.py --session ses-… src/teleop/record_quest.py

It streams a gzip'd tar through `antioch service exec` stdin into
/workspace/project and then compares checksums.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/workspace/project"


def changed_files() -> list[str]:
    """
    Modified, added and untracked-but-not-ignored files, as git reports them.

    :return: Repository-relative POSIX paths.
    """

    out = subprocess.run(
        ["git", "ls-files", "--modified", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return sorted({line.strip() for line in out.splitlines() if line.strip() and (ROOT / line.strip()).is_file()})


def expand(paths: list[str]) -> list[str]:
    """
    Expand directories into the files git would track under them.

    :param paths: Files or directories, relative to the repository root or absolute.
    :return: Repository-relative POSIX paths.
    """

    result: set[str] = set()
    for raw in paths:
        path = Path(raw).resolve()
        relative = path.relative_to(ROOT).as_posix()
        if path.is_dir():
            out = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", relative],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            result.update(line.strip() for line in out.splitlines() if (ROOT / line.strip()).is_file())
        elif path.is_file():
            result.add(relative)
        else:
            raise SystemExit(f"no such file or directory: {raw}")
    return sorted(result)


def antioch(args: list[str], stdin: bytes | None = None) -> str:
    completed = subprocess.run(["uv", "run", "antioch", *args], cwd=ROOT, input=stdin, capture_output=True)
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout.decode(errors="replace") + completed.stderr.decode(errors="replace"))
        raise SystemExit(f"antioch {' '.join(args[:3])} failed with exit code {completed.returncode}")
    return completed.stdout.decode(errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description="Push local changes to the running Antioch session")
    parser.add_argument("paths", nargs="*", help="Files or directories; default is every change git sees")
    parser.add_argument("--session", help="Session ID; default is your only running session of this project")
    args = parser.parse_args()

    files = expand(args.paths) if args.paths else changed_files()
    if not files:
        print("nothing to push")
        return 0

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for rel in files:
            info = tar.gettarinfo(str(ROOT / rel), arcname=rel)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with open(ROOT / rel, "rb") as handle:
                tar.addfile(info, handle)
    payload = base64.b64encode(buffer.getvalue())

    session = ["--session", args.session] if args.session else []
    # --no-stream: no simulator; the base64 text survives a terminal-mode stdin.
    antioch(
        ["service", "exec", *session, "--no-stream", "--", "bash", "-c", f"base64 -d | tar -xzf - -C {REMOTE_ROOT}"],
        stdin=payload,
    )

    listing = antioch(["service", "exec", *session, "--no-stream", "--", "md5sum", *files])
    remote = {}
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 32:
            remote[parts[1]] = parts[0]
    mismatched = [rel for rel in files if remote.get(rel) != hashlib.md5((ROOT / rel).read_bytes()).hexdigest()]
    for rel in files:
        print(f"{'FAILED ' if rel in mismatched else 'pushed '} {rel}")
    if mismatched:
        print(f"{len(mismatched)} file(s) differ on the session", file=sys.stderr)
        return 1
    print(f"{len(files)} file(s) match on the session ({len(payload)} bytes sent)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
