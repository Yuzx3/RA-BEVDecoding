"""Dry-run by default. Install only against recognized supplied source versions."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    repo = Path(args.repo).resolve()
    if not (repo / "mmdet3d/datasets/builder.py").is_file():
        raise FileNotFoundError("--repo must be the repository root")
    manifest = json.loads((here / "manifest.json").read_text(encoding="utf-8"))
    changes = []
    for name, record in manifest.items():
        src = here / "overlay" / name
        dst = (repo / name).resolve()
        if repo not in dst.parents:
            raise ValueError("Unsafe destination: " + str(dst))
        if sha(src) != record["new_sha256"]:
            raise ValueError("Package checksum mismatch: " + name)
        old = sha(dst) if dst.is_file() else None
        if old == record["new_sha256"]:
            print("UNCHANGED", name)
            continue
        if old not in record["allowed_original_sha256"]:
            raise ValueError("Unrecognized local edits in {}. No files installed; compare manually.".format(name))
        changes.append((src, dst, name, old))
        print("REPLACE" if old else "ADD", name)
    if not args.apply:
        print("Dry run only. Add --apply after reviewing README_CN.md.")
        return
    if not changes:
        print("Already installed.")
        return
    backup = repo / ("integration_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    backup.mkdir()
    for src, dst, name, old in changes:
        if old:
            saved = backup / name
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, saved)
    (backup / "changed_files.json").write_text(json.dumps(
        [{"path": name, "original_sha256": old, "was_new": old is None}
         for _, _, name, old in changes], indent=2), encoding="utf-8")
    for src, dst, name, old in changes:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print("Installed. Originals preserved at", backup)


if __name__ == "__main__":
    main()
