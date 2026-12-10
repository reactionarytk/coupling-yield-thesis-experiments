"""Create, verify and restore a private experiment archive without overwriting files."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

MANIFEST = "_experiment_backup_manifest.json"
CHUNK = 1024 * 1024


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return digest(stream)


def member_key(name):
    key = PurePosixPath(name)
    if not key.parts or key.is_absolute() or ".." in key.parts or "\\" in name or str(key) != name:
        raise ValueError(f"Unsafe or noncanonical member name: {name}")
    return key


def checked_path(root, name):
    key = member_key(name)
    path = root.joinpath(*key.parts)
    if path.resolve() != path:
        raise ValueError(f"Symlink or redirect in selected path: {name}")
    return path


def collect(root, headings, exclusions, archive):
    files = {}
    skipped = {member_key(name) for name in exclusions}
    for name in headings:
        head = checked_path(root, name)
        if archive == head or archive.is_relative_to(head):
            raise ValueError("Place the archive outside its source tree")
        if not head.exists():
            raise FileNotFoundError(head)
        paths = head.rglob("*") if head.is_dir() else (head,)
        for candidate in paths:
            rel = candidate.relative_to(root).as_posix()
            path = checked_path(root, rel)
            if path.is_dir() or PurePosixPath(rel) in skipped:
                continue
            if not path.is_file() or rel == MANIFEST:
                raise ValueError(f"Unsupported input: {rel}")
            files[rel] = path
    if not files:
        raise ValueError("The backup contains no data files")
    return dict(sorted(files.items()))


def metadata(archive):
    files = {}
    manifest = None
    for member in archive:
        member_key(member.name)
        if not member.isfile() or member.name in files:
            raise ValueError(f"Unexpected or duplicate member: {member.name}")
        if member.name == MANIFEST:
            if manifest is not None:
                raise ValueError("Duplicate manifest")
            with archive.extractfile(member) as handle:
                manifest = json.load(handle)
            continue
        with archive.extractfile(member) as handle:
            files[member.name] = {"bytes": member.size, "sha256": digest(handle)}
    if not isinstance(manifest, dict) or manifest.get("format") != 1 or manifest.get("files") != files:
        raise ValueError("Archive members do not match the backup manifest")
    return manifest


def verify(path):
    with tarfile.open(path, "r:*") as archive:
        return metadata(archive)


def create(root, target, paths, exclusions):
    if target.exists():
        raise FileExistsError(target)
    files = collect(root, paths, exclusions, target)
    manifest = {"format": 1, "files": {
        name: {"bytes": p.stat().st_size, "sha256": file_digest(p)}
        for name, p in files.items()
    }}
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, stage_name = tempfile.mkstemp(prefix=".private-backup-", dir=target.parent)
    os.close(fd)
    stage = Path(stage_name)
    try:
        with tarfile.open(stage, "w:gz", compresslevel=4) as archive:
            buf = json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()
            record = tarfile.TarInfo(MANIFEST)
            record.mode, record.size = 0o600, len(buf)
            archive.addfile(record, io.BytesIO(buf))
            for name, path in files.items():
                member = tarfile.TarInfo(name)
                member.mode, member.size = 0o600, manifest["files"][name]["bytes"]
                with path.open("rb") as stream:
                    archive.addfile(member, stream)
        verify(stage)
        os.link(stage, target)
    finally:
        stage.unlink(missing_ok=True)
    return manifest


def restore(path, root):
    manifest = verify(path)
    root.mkdir(parents=True, exist_ok=True)
    destinations = {name: checked_path(root, name) for name in manifest["files"]}
    for name, destination in destinations.items():
        if destination.exists() and (
            not destination.is_file() or file_digest(destination) != manifest["files"][name]["sha256"]
        ):
            raise FileExistsError(f"Existing different file: {destination}")
    with tarfile.open(path, "r:*") as archive:
        for member in archive:
            if member.name == MANIFEST:
                continue
            destination = destinations[member.name]
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=".restore-", dir=destination.parent)
            temp = Path(temp_name)
            try:
                sha = hashlib.sha256()
                with os.fdopen(fd, "wb") as target, archive.extractfile(member) as source:
                    while data := source.read(CHUNK):
                        target.write(data)
                        sha.update(data)
                if sha.hexdigest() != manifest["files"][member.name]["sha256"]:
                    raise ValueError(f"Member changed during restore: {member.name}")
                os.link(temp, destination)
            finally:
                temp.unlink(missing_ok=True)
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("create", "verify", "restore"))
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--root", default=Path.cwd(), type=Path)
    cli.add_argument("--exclude", action="append", default=[])
    cli.add_argument("paths", nargs="*")
    args = cli.parse_intermixed_args()
    archive = args.archive.resolve()
    if args.operation == "create":
        if not args.paths:
            cli.error("create requires explicit relative paths")
        manifest = create(args.root.resolve(), archive, args.paths, args.exclude)
    elif args.operation == "verify":
        manifest = verify(archive)
    else:
        manifest = restore(archive, args.root.resolve())
    print(json.dumps({"archive": archive.name, "sha256": file_digest(archive),
                      "bytes": archive.stat().st_size, "members": len(manifest["files"])},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
