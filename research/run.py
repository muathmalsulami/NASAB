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
    workspace = Path(workspace).resolve()
    if workspace == ROOT or ROOT.is_relative_to(workspace):
        raise ValueError("Choose a separate workspace directory")
    if any(workspace.is_relative_to(ROOT / d)
           for d in ("research", "nasab", "tests", "assets")):
        raise ValueError("Workspace cannot be inside a source directory")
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
        if any(parent.is_symlink() for parent in target.parents
               if parent != workspace and parent.is_relative_to(workspace)):
            raise ValueError(f"Refusing symlinked destination: {target}")
    for source, relative in sources:
        target = workspace / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    return workspace, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stage", "test", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("workspace", type=Path)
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
            command = [sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py"]
        else:
            command = [sys.executable, args.script, *args.args]
        return subprocess.run(command, cwd=workspace, check=False).returncode
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
