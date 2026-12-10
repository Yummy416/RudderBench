#!/usr/bin/env python3
"""Check a clean release tree or the exact Git index for secrets, unexpected files and hash drift."""
import argparse
import hashlib
import ipaddress
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "MANIFEST.sha256"
MAX_BYTES = 100 * 1024 * 1024
BLOCKED_PARTS = {".env", ".ssh", ".aws", ".config", ".git", ".npm", ".npmrc", ".netrc", ".runtime",
                 ".panel-cache", ".cleared-runs", ".work", ".venv", "__pycache__", "node_modules", "runs", ".DS_Store"}
FILE_SUFFIXES = {".py", ".mjs", ".js", ".html", ".css", ".md", ".json", ".txt", ".sha256"}
SPECIAL = {"Dockerfile", ".gitignore", ".dockerignore", ".gitattributes", ".env.example", ".python-version"}
PATTERNS = {
    "private key": rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY(?: BLOCK)?-----",
    "provider token": rb"(?<![\w-])(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{32,}|glpat-[\w-]{18,}|npm_[A-Za-z0-9]{25,}|xox[baprs]-[\w-]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16})(?![\w-])",
    "two-part model key": rb"(?<![A-Za-z0-9])(?:[a-fA-F0-9]{32}\.[A-Za-z0-9_-]{12,})(?![A-Za-z0-9])",
    "credential in URL": rb"(?i)\b(?:https?|ssh|sftp)://[^\s/:@]+:[^\s/@]+@",
    "literal credential": rb"""(?i)(?:password|passwd|api[_-]?key|client[_-]?secret|access[_-]?token|auth[_-]?token)["']?\s*[:=]\s*["']([\w./+-]{12,})["']""",
    "literal numeric password": rb"""(?i)(?:password|passwd)["']?\s*[:=]\s*["']?[0-9]{4,}["']?(?=\s|,|$)""",
    "workstation path": rb"""(?i)(?:/U[s]ers/[^/\s"'<>]+|/(?:data\d*|mnt)/[^/\s"'<>]+/|/(?:root|home/[^/\s]+?)/\.ssh/|/home/(?!node\b)[\w.-]+/|[a-z]:[\\/]+Users[\\/]+[^\\/\s"'<>]+)""",
    "personal SSH target": rb"(?i)\bssh\s+(?:-\S+\s+)*[\w.-]+@[\w.-]+",
}
PRIVATE_NETS = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
                       "100.64.0.0/10", "169.254.0.0/16", "fc00::/7", "fe80::/10"))
IPV4 = re.compile(rb"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
IPV6 = re.compile(rb"(?i)(?<![\w:])(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f]):[0-9a-f:]+(?![\w:])")


def source_files(staged):
    if staged:
        run = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True, check=True)
        if Path(run.stdout.decode().strip()).resolve() != ROOT:
            raise ValueError("Run --staged inside this package's own Git repository.")
        entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT).split(b"\0")
        for entry in filter(None, entries):
            info, raw = entry.split(b"\t", 1)
            mode, oid, stage = info.split()
            if mode not in (b"100644", b"100755") or stage != b"0":
                raise ValueError("Git index contains a symlink, submodule or unresolved file")
            size = int(subprocess.check_output(["git", "cat-file", "-s", oid.decode()], cwd=ROOT))
            if size > MAX_BYTES:
                raise ValueError("Oversized Git blob")
            yield raw.decode("utf-8"), subprocess.check_output(["git", "cat-file", "blob", oid.decode()], cwd=ROOT)
    else:
        def walk(directory):
            for p in sorted(directory.iterdir()):
                if directory == ROOT and p.name == ".git":
                    continue
                rel = p.relative_to(ROOT).as_posix()
                if p.is_symlink() or p.name in BLOCKED_PARTS or p.name.startswith("._"):
                    raise ValueError(f"Local, generated or linked path in the release tree: {rel}")
                if p.is_dir():
                    yield from walk(p)
                elif p.is_file() and p.stat().st_size <= MAX_BYTES:
                    yield rel, p.read_bytes()
                else:
                    raise ValueError(f"Unsupported or oversized file: {rel}")
        yield from walk(ROOT)


def inspect(name, data):
    path = Path(name)
    if any(p in BLOCKED_PARTS or p.startswith("._") for p in path.parts):
        raise ValueError(f"Forbidden path: {name}")
    if path.name not in SPECIAL and (path.suffix not in FILE_SUFFIXES or path.name.startswith(".env")):
        raise ValueError(f"Unexpected file type: {name}")
    if re.search(r"(?i)(?:^id_(?:rsa|dsa|ecdsa|ed25519)|^(?:secrets?|credentials?)[.-])", path.name):
        raise ValueError(f"Sensitive filename: {name}")
    data.decode("utf-8")
    for kind, pattern in PATTERNS.items():
        hit = re.search(pattern, data)
        if hit:
            line = 1 + data.count(b"\n", 0, hit.start())
            raise ValueError(f"{name}:{line}: {kind}")
    if name == ".env.example":
        fields = [s.strip() for s in data.decode().splitlines() if s.strip() and not s.lstrip().startswith("#")]
        if not fields or not all(re.fullmatch(r"[A-Z][A-Z0-9_]*=", s) for s in fields):
            raise ValueError("Environment example must have empty credential values")
    for pattern in (IPV4, IPV6):
        for m in pattern.finditer(data):
            raw = m.group().decode()
            try:
                addr = ipaddress.ip_address(raw)
            except ValueError:
                continue
            if any(addr.version == net.version and addr in net for net in PRIVATE_NETS):
                # The scanner documents the canonical network prefixes it detects.
                if name == "scripts/check_release.py" and data[m.end():m.end()+1] == b"/" and any(addr == n.network_address for n in PRIVATE_NETS):
                    continue
                raise ValueError(f"{name}:{1+data.count(bytes([10]), 0, m.start())}: private network address")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--staged", action="store_true", help="Read Git index blobs, including dotfiles")
    group.add_argument("--write-manifest", action="store_true", help="Update the clean tree's SHA-256 manifest after inspection")
    args = cli.parse_args()
    sums = {}
    manifest = None
    for name, data in source_files(args.staged):
        inspect(name, data)
        if name == MANIFEST:
            manifest = data
        else:
            sums[name] = hashlib.sha256(data).hexdigest()
    expected = "".join(f"{sums[f]}  {f}\n" for f in sorted(sums)).encode()
    if args.write_manifest:
        (ROOT / MANIFEST).write_bytes(expected)
    elif expected != manifest or not sums:
        raise ValueError("Files added, changed or missing relative to MANIFEST.sha256.")
    print(f"{len(sums)} 个发布文件及清单通过检查。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
