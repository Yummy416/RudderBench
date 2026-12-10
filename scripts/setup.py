#!/usr/bin/env python3
"""Build the ten pinned Linux/amd64 workers, or check their immutable image IDs."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deployment"
LOCK = json.loads((DEPLOY / "environment.lock.json").read_text())
PUBLIC = json.loads((DEPLOY / "agents.json").read_text())
RECEIPT = ROOT / ".runtime" / "images.json"


def docker(*args):
    subprocess.run(["docker", *args], cwd=ROOT, check=True, env=dict(os.environ, DOCKER_BUILDKIT="1"))


def describe(ref):
    p = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", ref],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def bases():
    aliases = {}
    for name, row in LOCK["images"].items():
        expected = row["id"] + " " + LOCK["platform"]
        if describe(row["id"]) != expected:
            docker("pull", "--platform", LOCK["platform"], row["registry_ref"])
        if describe(row["id"]) != expected:
            raise ValueError(f"Wrong image digest or platform for {name}")
        alias = "rudderbench/base-" + name + ":" + row["id"].split(":")[1][:16]
        docker("tag", row["id"], alias)
        aliases[name] = alias
    return aliases


def check_client(name, image):
    uid = "10000:10000" if name == "hermes-agent" else "1000:1000"
    docker("run", "--rm", "--pull=never", "--network=none", "--read-only", "--user", uid,
           "--cap-drop=ALL", "--security-opt", "no-new-privileges", "--entrypoint", "python3", image,
           "-B", "/opt/rudderbench/install_client.py", "check", name)


def build(name, aliases):
    tag = PUBLIC[name]["container_image"]
    base = aliases["hermes" if name == "hermes-agent" else "node"]
    docker("build", "--platform", LOCK["platform"], "--pull=false",
           "--build-arg", "BASE_IMAGE=" + base, "--build-arg", "CLIENT=" + name, "--tag", tag, ".")
    info = describe(tag).split()
    if len(info) != 2 or info[1] != LOCK["platform"]:
        raise ValueError(f"Missing built image: {name}")
    check_client(name, info[0])
    return name, info[0]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--jobs", type=int, default=2, choices=range(1, 11), metavar="1..10")
    args = cli.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("The client matrix uses a Linux x86_64 host. Dataset and fixture checks also run on macOS.")
    docker("version", "--format", "{{.Server.Version}}")
    if args.check:
        images = json.loads(RECEIPT.read_text())
        if set(images) != set(PUBLIC):
            raise ValueError("Missing client images. Run setup.py first.")
        for name, image in images.items():
            if describe(image) != image + " " + LOCK["platform"]:
                raise ValueError(f"Missing pinned worker: {name}")
            check_client(name, image)
        return
    aliases = bases()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(build, name, aliases) for name in PUBLIC]
        images = dict(future.result() for future in futures)
    RECEIPT.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", dir=RECEIPT.parent, delete=False) as f:
        json.dump(images, f, indent=2, sort_keys=True)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, RECEIPT)
    print("Ready: 10 version-checked workers. Image IDs are in .runtime/images.json.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        sys.exit(str(e))
