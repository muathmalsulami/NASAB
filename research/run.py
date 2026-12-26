"""Stage and run byte-preserved research snapshots in their original layout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "research" / "legacy"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inventory():
    entries = json.loads((LEGACY / "index.json").read_text(encoding="utf-8"))
    for name, entry in entries.items():
        source = (LEGACY / entry["path"]).resolve()
        if Path(name).name != name or not source.is_relative_to(LEGACY):
            raise ValueError(f"Invalid snapshot path: {name}")
        if not source.is_file() or digest(source) != entry["sha256_lf"]:
            raise ValueError(f"Snapshot differs from index: {name}")
    return entries


def stage(workspace):
    requested = Path(workspace).absolute()
    if requested.is_symlink():
        raise ValueError("Workspace itself cannot be a symlink")
    workspace = requested.resolve()
    if workspace == ROOT or ROOT.is_relative_to(workspace):
        raise ValueError("Choose a separate workspace directory")
    if any(workspace.is_relative_to(ROOT / d)
           for d in ("research", "nasab", "tests", "assets", ".git", ".github")):
        raise ValueError("Workspace cannot be inside a source directory")
    if workspace.exists() and not workspace.is_dir():
        raise ValueError("Workspace must be a directory")
    if any(parent.exists() and not parent.is_dir() for parent in workspace.parents):
        raise ValueError("Workspace parent must be a directory")
    entries = inventory()
    sources = [(LEGACY / entry["path"], Path(name))
               for name, entry in entries.items()]
    sources += [(p, Path("nasab") / p.name) for p in (ROOT / "nasab").glob("*.py")]
    # Check every existing destination before writing anything.
    for source, relative in sources:
        target = workspace / relative
        if target.is_symlink() or (target.exists() and
                (not target.is_file() or digest(target) != digest(source))):
            raise ValueError(f"Refusing to overwrite a different file: {target}")
        if any(parent.is_symlink() or (parent.exists() and not parent.is_dir())
               for parent in target.parents
               if parent != workspace and parent.is_relative_to(workspace)):
            raise ValueError(f"Refusing non-directory or symlinked destination: {target}")
    for source, relative in sources:
        target = workspace / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation also prevents overwriting a concurrently created file.
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return workspace, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stage", "test", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("workspace", type=Path)
        if name == "test":
            sub.add_argument("--self-contained", action="store_true",
                             help="exclude the four named tests requiring unpublished research artifacts")
        if name == "run":
            sub.add_argument("script")
            sub.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.command == "run":
            entries = inventory()
            if args.script not in entries or args.script.startswith("test_"):
                parser.error("Choose a non-test script listed in research/legacy/index.json")
        workspace, entries = stage(args.workspace)
        if args.command == "stage":
            print(f"Staged {len(entries)} snapshots in {workspace}")
            return 0
        if args.command == "test":
            if args.self_contained:
                command = [sys.executable, str(ROOT / "research" / "legacy_checks.py")]
            else:
                command = [sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py"]
        else:
            command = [sys.executable, args.script, *args.args]
        return subprocess.run(command, cwd=workspace, check=False).returncode
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
