from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout.strip()


def host_port(container: str, port: int) -> str:
    """Host port mapped to a container port. Random mappings change on every restart."""
    return docker("port", container, str(port)).splitlines()[0].rsplit(":", 1)[1]


def remove(container: str) -> None:
    subprocess.run(["docker", "rm", "-f", container], capture_output=True)


def snapshot(container: str, src: str, dest: Path) -> Path:
    """Copy a container directory to the host for a raw byte scan."""
    shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    docker("cp", f"{container}:{src}", str(dest))
    return dest
