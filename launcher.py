"""Resilient launcher for the Memory MCP Server.

Ensures Docker Desktop and the Qdrant container are running before
starting the MCP server. If Docker or Qdrant aren't available, it
will attempt to start them and wait for readiness.
"""

import subprocess
import sys
import time
import urllib.request
import os

SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
COMPOSE_FILE = os.path.join(SERVER_DIR, "docker-compose.yml")
QDRANT_URL = "http://localhost:6333/readyz"

MAX_DOCKER_WAIT = 60      # seconds to wait for Docker Desktop
MAX_QDRANT_WAIT = 30      # seconds to wait for Qdrant readiness
POLL_INTERVAL = 2          # seconds between checks

DOCKER_PIPE = r"\\.\pipe\docker_engine"


def log(msg: str) -> None:
    print(f"[memory-launcher] {msg}", file=sys.stderr)


def is_docker_desktop_process_running() -> bool:
    """Check if Docker Desktop is already running as a process (fast, no CLI)."""
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq Docker Desktop.exe", "/NH"],
            capture_output=True, text=True, timeout=5,
        )
        return "Docker Desktop.exe" in result.stdout
    except Exception:
        return False


def is_docker_engine_responsive() -> bool:
    """Check if the Docker engine is accepting commands."""
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True, timeout=15,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def is_docker_pipe_available() -> bool:
    """Quick check: does the Docker named pipe exist (Windows)?"""
    return os.path.exists(DOCKER_PIPE)


def start_docker() -> bool:
    """Launch Docker Desktop on Windows without showing the GUI window."""
    if is_docker_desktop_process_running():
        log("Docker Desktop process already running, not re-launching")
        return True

    docker_paths = [
        os.path.expandvars(r"%ProgramFiles%\Docker\Docker\Docker Desktop.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Docker\Docker Desktop.exe"),
    ]
    for path in docker_paths:
        if os.path.exists(path):
            log(f"Starting Docker Desktop from {path} (minimized)")
            si = subprocess.STARTUPINFO()
            si.dwFlags = subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 7  # SW_SHOWMINNOACTIVE
            subprocess.Popen(
                [path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                startupinfo=si,
                creationflags=subprocess.DETACHED_PROCESS,
            )
            return True
    return False


def wait_for_docker() -> bool:
    # Fast path: pipe exists and engine responds
    if is_docker_engine_responsive():
        log("Docker is running")
        return True

    # If Docker Desktop process is running but engine is slow, just wait
    if is_docker_desktop_process_running() or is_docker_pipe_available():
        log("Docker Desktop running but engine slow, waiting...")
    else:
        log("Docker not running, attempting to start...")
        if not start_docker():
            log("ERROR: Could not find or start Docker Desktop")
            return False

    elapsed = 0
    while elapsed < MAX_DOCKER_WAIT:
        time.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL
        if is_docker_engine_responsive():
            log(f"Docker ready after {elapsed}s")
            return True
        if elapsed % 10 == 0:
            log(f"Waiting for Docker... ({elapsed}s)")

    log(f"ERROR: Docker did not start within {MAX_DOCKER_WAIT}s")
    return False


def is_qdrant_ready() -> bool:
    try:
        resp = urllib.request.urlopen(QDRANT_URL, timeout=3)
        return resp.status == 200
    except Exception:
        return False


def is_qdrant_container_running() -> bool:
    try:
        result = subprocess.run(
            ["docker", "container", "inspect", "-f", "{{.State.Running}}", "memory-qdrant"],
            capture_output=True, text=True, timeout=10,
        )
        return result.stdout.strip() == "true"
    except Exception:
        return False


def start_qdrant() -> bool:
    log("Starting Qdrant container via docker-compose...")
    try:
        result = subprocess.run(
            ["docker", "compose", "-f", COMPOSE_FILE, "up", "-d"],
            capture_output=True, text=True, timeout=30,
            cwd=SERVER_DIR,
        )
        if result.returncode != 0:
            # Try legacy docker-compose command
            result = subprocess.run(
                ["docker-compose", "-f", COMPOSE_FILE, "up", "-d"],
                capture_output=True, text=True, timeout=30,
                cwd=SERVER_DIR,
            )
        return result.returncode == 0
    except Exception as e:
        log(f"ERROR starting Qdrant: {e}")
        return False


def wait_for_qdrant() -> bool:
    if is_qdrant_ready():
        log("Qdrant is ready")
        return True

    if not is_qdrant_container_running():
        if not start_qdrant():
            log("ERROR: Could not start Qdrant container")
            return False

    elapsed = 0
    while elapsed < MAX_QDRANT_WAIT:
        time.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL
        if is_qdrant_ready():
            log(f"Qdrant ready after {elapsed}s")
            return True
        if elapsed % 10 == 0:
            log(f"Waiting for Qdrant... ({elapsed}s)")

    log(f"ERROR: Qdrant did not become ready within {MAX_QDRANT_WAIT}s")
    return False


def run_server() -> None:
    """Import and run the MCP server in-process (preserves stdio transport)."""
    sys.path.insert(0, SERVER_DIR)
    os.chdir(SERVER_DIR)

    from server import mcp

    transport = "stdio"
    if "--http" in sys.argv:
        transport = "streamable-http"

    log(f"Starting Memory MCP Server (transport={transport})")
    mcp.run(transport=transport)


def main() -> None:
    if not wait_for_docker():
        log("FATAL: Cannot proceed without Docker. Server will not start.")
        sys.exit(1)

    if not wait_for_qdrant():
        log("FATAL: Cannot proceed without Qdrant. Server will not start.")
        sys.exit(1)

    run_server()


if __name__ == "__main__":
    main()
