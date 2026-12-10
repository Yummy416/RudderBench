"""Install and verify one locked client inside its worker image."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import tarfile
from time import sleep
from urllib.error import URLError
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


SPEC = Path(__file__).resolve().parent
CLIENT_ROOT = Path("/opt/client")
CACHE = Path("/opt/rudderbench-cache")
LOCK = json.loads((SPEC / "environment.lock.json").read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(actual, expected, what):
    if actual != expected:
        raise ValueError(f"{what}: expected {expected}, found {actual}")


def install_npm(name, entry):
    dest = CLIENT_ROOT / "install"
    dest.mkdir(parents=True)
    for f in ("package.json", "package-lock.json"):
        shutil.copyfile(SPEC / "locks" / name / f, dest / f)
    check(digest(dest / "package-lock.json"), entry["lock_sha256"], "npm lock")
    os.chown(dest, 1000, 1000)
    with TemporaryDirectory() as home:
        os.chown(home, 1000, 1000)
        subprocess.run(
            ["npm", "ci", "--no-audit", "--no-fund", "--prefer-offline", "--registry=https://registry.npmjs.org"],
            cwd=dest, env=dict(os.environ, HOME=home, npm_config_cache=str(CACHE / "npm")),
            user=1000, group=1000, extra_groups=[], check=True,
        )


def install_release(name, entry):
    dest = CLIENT_ROOT / entry["executable"]
    dest.parent.mkdir(parents=True)
    with TemporaryDirectory() as tmp:
        artifact = CACHE / entry["download_sha256"]
        if not artifact.is_file() or digest(artifact) != entry["download_sha256"]:
            request = Request(entry["download_url"], headers={"User-Agent": "RudderBench-reproduction"})
            for attempt in range(3):
                try:
                    with urlopen(request, timeout=120) as source, (Path(tmp) / "download").open("wb") as out:
                        shutil.copyfileobj(source, out, 1024 * 1024)
                    check(digest(Path(tmp) / "download"), entry["download_sha256"], "upstream artifact")
                    shutil.copyfile(Path(tmp) / "download", artifact)
                    break
                except (URLError, TimeoutError, ValueError):
                    if attempt == 2:
                        raise
                    sleep(2 ** attempt)
        if entry.get("archive"):
            with tarfile.open(artifact, "r:*") as tar:
                matches = [m for m in tar.getmembers() if m.isfile() and PurePosixPath(m.name).name == name]
                if len(matches) != 1:
                    raise ValueError(f"Expected a single {name} executable in the release")
                with tar.extractfile(matches[0]) as source, dest.open("wb") as out:
                    shutil.copyfileobj(source, out)
        else:
            shutil.copyfile(artifact, dest)
    dest.chmod(0o755)


def verify(name, entry):
    kind = entry["mode"]
    base = LOCK["images"]["hermes" if kind == "image" else "node"]
    check(platform.machine(), "x86_64", "architecture")
    check(subprocess.check_output(["node", "--version"], text=True).strip(), "v" + base["node_version"], "Node")
    check(subprocess.check_output(["npm", "--version"], text=True).strip(), base["npm_version"], "npm")
    if kind == "image":
        # The image config digest locks the complete upstream Python environment.
        if not os.access("/opt/hermes/bin/hermes", os.X_OK):
            raise ValueError("Hermes executable missing from the pinned base image")
    else:
        executable = CLIENT_ROOT / entry["executable"]
        check(digest(executable), entry["executable_sha256"], name)
        if not os.access(executable, os.X_OK):
            raise ValueError(f"Not executable: {executable}")
    if kind == "npm":
        dest = CLIENT_ROOT / "install"
        check(digest(dest / "package-lock.json"), entry["lock_sha256"], "installed npm lock")
        meta = json.loads((dest / "node_modules" / entry["package"] / "package.json").read_text())
        check(meta["version"], entry["version"], entry["package"])
    print(f"Verified {name}: {entry['version']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "check"])
    parser.add_argument("client", choices=LOCK["agents"])
    args = parser.parse_args()
    spec = LOCK["agents"][args.client]
    if args.action == "install" and spec["mode"] == "npm":
        install_npm(args.client, spec)
    if args.action == "install" and spec["mode"] == "release":
        install_release(args.client, spec)
    verify(args.client, spec)
