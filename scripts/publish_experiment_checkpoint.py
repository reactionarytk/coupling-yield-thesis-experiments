"""Commit an explicit public experiment checkpoint and verify the pushed ref."""

import argparse
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

PROTECTED_DIRS = {"private", "data-raw", "raw", "molecules", "checkpoints", "weights"}
PROTECTED_SUFFIXES = {".jsonl", ".xlsx", ".rar", ".tar", ".gz", ".pt", ".pth", ".pkl", ".pickle",
                      ".safetensors", ".gbw", ".xyz", ".sdf"}
PROTECTED_NAMES = {"suzuki1.csv", "source_cache.jsonl", "source_extraction_evidence.json",
                   "suzuki_role_split_manifest.csv", "id_rsa", "id_ed25519"}
SECRETS = re.compile(rb"(?:github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|"
                     rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----)")


def git(repo, *args, capture=True):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    result = subprocess.run(["git", "-C", str(repo), *args], env=env,
                            check=True, capture_output=capture)
    return result.stdout.decode() if capture else ""


def public_name(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError(f"Expected a repository-relative path: {name}")
    parts = tuple(p.lower() for p in path.parts)
    protected = (set(parts) & PROTECTED_DIRS or path.suffix.lower() in PROTECTED_SUFFIXES
                 or parts[-1] in PROTECTED_NAMES or parts[-1].startswith((".env", "oof"))
                 or "atom_mapping" in parts[-1] or "per_record" in parts[-1])
    if protected:
        raise ValueError(f"Keep this path in private backups: {name}")
    return path


def listed(output):
    return {p.lstrip("\n") for p in output.split("\0") if p.lstrip("\n")}


def check_worktree_file(repo, name):
    relative = public_name(name)
    p = repo.joinpath(*relative.parts)
    if p.is_symlink():
        raise ValueError(f"Checkpoint cannot include a symlink: {name}")
    if not p.is_file():
        return
    if p.stat().st_size > 50 * 1024 * 1024:
        raise ValueError(f"Checkpoint file exceeds the small-artifact limit: {name}")
    if SECRETS.search(p.read_bytes()):
        raise ValueError(f"Possible credential in staged file: {name}")


def stage_commit(repo, paths, message):
    explicit = [str(public_name(path)) for path in paths]
    candidates = listed(git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *explicit))
    prior = listed(git(repo, "diff", "--cached", "--name-only", "-z"))
    if not prior.issubset(candidates):
        raise ValueError("The index already holds paths outside this checkpoint")
    if not candidates:
        raise ValueError("No checkpoint files matched the explicit paths")
    for path in sorted(candidates):
        check_worktree_file(repo, path)
    git(repo, "add", "--", *explicit)
    staged = listed(git(repo, "diff", "--cached", "--name-only", "-z"))
    if not staged.issubset(candidates):
        raise ValueError("An unexpected path is staged")
    if not staged:
        raise ValueError("There are no changes to commit; use --push-only for an existing commit")
    git(repo, "commit", "-m", message, capture=False)


def guard_history(repo, base):
    names = listed(git(repo, "log", "--format=", "--name-only", "-z", f"{base}..HEAD"))
    for name in sorted(names):
        public_name(name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=Path.cwd())
    cli.add_argument("--branch", required=True)
    cli.add_argument("--remote", default="origin")
    cli.add_argument("--base", default="origin/main", help="Already-published revision for the safety review")
    cli.add_argument("--message")
    cli.add_argument("--push-only", action="store_true")
    cli.add_argument("paths", nargs="*")
    args = cli.parse_intermixed_args()
    repo = Path(git(args.repo, "rev-parse", "--show-toplevel").strip())
    branch = git(repo, "symbolic-ref", "--short", "HEAD").strip()
    if branch != args.branch or branch in {"main", "master"} or branch == args.base.rsplit("/", 1)[-1]:
        cli.error("Use the intended independent experiment branch")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.remote):
        cli.error("Use a configured Git remote name")
    git(repo, "remote", "get-url", args.remote)
    git(repo, "rev-parse", "--verify", f"{args.base}^{{commit}}")
    if args.push_only:
        if args.message or args.paths:
            cli.error("--push-only publishes the current commit without staging files")
        if git(repo, "diff", "--cached", "--name-only"):
            cli.error("The index contains unpublished staged changes")
    else:
        if not args.message or not args.paths:
            cli.error("Provide a message and the explicitly reviewed public paths")
        stage_commit(repo, args.paths, args.message)
    guard_history(repo, args.base)
    commit = git(repo, "rev-parse", "HEAD").strip()
    ref = f"refs/heads/{branch}"
    print(f"local_branch={branch} local_commit={commit}", flush=True)
    try:
        git(repo, "push", args.remote, f"{commit}:{ref}", capture=False)
        actual = git(repo, "ls-remote", "--exit-code", "--heads", args.remote, ref).strip().split("\t")
    except subprocess.CalledProcessError:
        print("No verified remote checkpoint. Keep the local commit and save a durable fallback.", file=sys.stderr)
        return 1
    if actual != [commit, ref]:
        print(f"The remote ref did not verify against commit {commit}.", file=sys.stderr)
        return 1
    print(f"verified_remote_ref={ref} verified_remote_commit={commit}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(f"Checkpoint stopped: {exc}", file=sys.stderr)
        sys.exit(2)
