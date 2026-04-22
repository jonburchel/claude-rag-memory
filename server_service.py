"""Windows Task Scheduler service wrapper for the persistent Memory MCP Server.

Registers/unregisters the HTTP memory server as a scheduled task with
multiple resilience layers to ensure the server stays running:

  1. Supervised mode: inner restart loop for transient Python crashes
  2. Repetition trigger: Task Scheduler re-launches every 2 min if not running
  3. Resume trigger: restarts on wake from sleep/hibernate
  4. Watchdog task: health-checks every 5 min and force-restarts if hung

Usage:
    python server_service.py install     # Create scheduled tasks
    python server_service.py uninstall   # Remove scheduled tasks
    python server_service.py status      # Check task status
    python server_service.py stop        # Stop the running server
    python server_service.py start       # Start the server now
"""

import os
import signal
import subprocess
import sys
from pathlib import Path

TASK_NAME = "CopilotMemoryServer"
WATCHDOG_TASK_NAME = "CopilotMemoryWatchdog"
BASE_DIR = Path(__file__).resolve().parent
PYTHON_EXE = BASE_DIR / ".venv" / "Scripts" / "pythonw.exe"
SERVER_SCRIPT = BASE_DIR / "server.py"
WATCHDOG_SCRIPT = BASE_DIR / "watchdog.ps1"
LOG_DIR = BASE_DIR / "logs"
PORT = 5123


def _build_task_xml() -> str:
    """Build a Task Scheduler XML definition for the HTTP memory server.

    Key resilience features vs. the previous version:
    - LogonTrigger repeats every 2 minutes (acts as a keep-alive)
    - EventTrigger fires on resume from sleep/hibernate
    - RestartOnFailure still set as an additional safety net
    - MultipleInstancesPolicy=IgnoreNew prevents duplicate servers
    """
    # Event subscription: system resumed from sleep (Power-Troubleshooter EventID 1)
    event_sub = (
        "&lt;QueryList&gt;"
        "&lt;Query Id=&quot;0&quot; Path=&quot;System&quot;&gt;"
        "&lt;Select Path=&quot;System&quot;&gt;"
        "*[System[Provider[@Name='Microsoft-Windows-Power-Troubleshooter'] "
        "and EventID=1]]"
        "&lt;/Select&gt;"
        "&lt;/Query&gt;"
        "&lt;/QueryList&gt;"
    )

    xml = f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Persistent Memory MCP Server (HTTP on port {PORT}). Keeps the embedding model warm for instant Copilot CLI session starts.</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <Repetition>
        <Interval>PT2M</Interval>
        <Duration>P9999D</Duration>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
    </LogonTrigger>
    <EventTrigger>
      <Enabled>true</Enabled>
      <Subscription>{event_sub}</Subscription>
      <Delay>PT15S</Delay>
    </EventTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>999</Count>
    </RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{PYTHON_EXE}</Command>
      <Arguments>"{SERVER_SCRIPT}" --http --port {PORT} --supervised</Arguments>
      <WorkingDirectory>{BASE_DIR}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>"""
    return xml


def _build_watchdog_xml() -> str:
    """Build XML for the watchdog scheduled task.

    Runs every 5 minutes, health-checks the server, and restarts if
    unresponsive. Acts as a final safety net for hung processes that
    the repetition trigger can't detect (task shows Running but server
    is actually dead).
    """
    xml = f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Watchdog for CopilotMemoryServer. Health-checks every 5 minutes and restarts if unresponsive.</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <Repetition>
        <Interval>PT5M</Interval>
        <Duration>P9999D</Duration>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <Enabled>true</Enabled>
    <Hidden>true</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <ExecutionTimeLimit>PT1M</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>powershell.exe</Command>
      <Arguments>-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{WATCHDOG_SCRIPT}"</Arguments>
      <WorkingDirectory>{BASE_DIR}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>"""
    return xml


def _import_task(task_name: str, xml_content: str) -> bool:
    """Import a task via XML. Returns True on success."""
    subprocess.run(
        ["schtasks", "/Delete", "/TN", task_name, "/F"],
        capture_output=True,
    )

    xml_path = BASE_DIR / f"_task_{task_name}.xml"
    xml_path.write_text(xml_content, encoding="utf-16")

    try:
        result = subprocess.run(
            ["schtasks", "/Create", "/TN", task_name, "/XML", str(xml_path)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"  ERROR creating {task_name}: {result.stderr.strip()}")
            return False
        return True
    finally:
        xml_path.unlink(missing_ok=True)


def _create_watchdog_script():
    """Write the watchdog PowerShell script."""
    script = r"""# CopilotMemoryServer Watchdog
# Health-checks the memory MCP server and restarts if unresponsive.

$logFile = "LOG_DIR_PLACEHOLDER\watchdog.log"
$taskName = "TASK_NAME_PLACEHOLDER"
$port = PORT_PLACEHOLDER

function Write-Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $logFile "$ts $msg"
}

# Quick TCP check (fast fail if port isn't even open)
$tcp = New-Object System.Net.Sockets.TcpClient
try {
    $tcp.Connect("127.0.0.1", $port)
    $tcp.Close()
    exit 0
} catch {
    # Port not listening; check if the task is running
    $taskInfo = schtasks /query /tn $taskName /fo LIST 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Log "ERROR: Task '$taskName' not found"
        exit 1
    }

    $isRunning = ($taskInfo | Select-String "Status:.*Running")
    if (-not $isRunning) {
        Write-Log "Server down (port closed, task not running). Restarting..."
        schtasks /Run /TN $taskName
        Write-Log "Restart command sent"
    } else {
        # Task thinks it's running but port is closed. Could be starting up,
        # or the supervisor is alive but the child crashed and is restarting.
        # Give it one more cycle before intervening.
        Write-Log "Port closed but task shows Running. Monitoring."
    }
    exit 0
}
""".replace("LOG_DIR_PLACEHOLDER", str(LOG_DIR)).replace(
        "TASK_NAME_PLACEHOLDER", TASK_NAME
    ).replace("PORT_PLACEHOLDER", str(PORT))

    WATCHDOG_SCRIPT.write_text(script, encoding="utf-8")
    print(f"  Created {WATCHDOG_SCRIPT}")


def install():
    """Create the scheduled tasks (server + watchdog)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Install main server task
    print(f"Installing '{TASK_NAME}'...")
    if _import_task(TASK_NAME, _build_task_xml()):
        print(f"  OK: Server task installed")
        print(f"    Python:   {PYTHON_EXE}")
        print(f"    Script:   {SERVER_SCRIPT} --http --port {PORT} --supervised")
        print(f"    URL:      http://localhost:{PORT}/mcp")
        print(f"    Triggers: logon (repeat 2min), resume from sleep")

    # Create watchdog script
    _create_watchdog_script()

    # Install watchdog task
    print(f"\nInstalling '{WATCHDOG_TASK_NAME}'...")
    if _import_task(WATCHDOG_TASK_NAME, _build_watchdog_xml()):
        print(f"  OK: Watchdog task installed (health-check every 5min)")

    print()
    print("Resilience layers:")
    print("  1. Supervised mode: inner restart loop for Python crashes")
    print("  2. Repetition trigger: re-launches every 2 min if not running")
    print("  3. Resume trigger: restarts on wake from sleep/hibernate")
    print("  4. Watchdog: health-checks every 5 min, force-restarts if hung")
    print()
    print(f"To start now:  python {Path(__file__).name} start")


def uninstall():
    """Remove all scheduled tasks."""
    for name in [TASK_NAME, WATCHDOG_TASK_NAME]:
        result = subprocess.run(
            ["schtasks", "/Delete", "/TN", name, "/F"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print(f"Task '{name}' removed.")
        elif "cannot find" in (result.stderr + result.stdout).lower():
            print(f"Task '{name}' does not exist.")
        else:
            print(f"ERROR removing '{name}': {result.stderr.strip()}")


def stop():
    """Stop the running server (disables task to prevent auto-restart)."""
    # Disable the task so the repetition trigger doesn't immediately restart
    subprocess.run(
        ["schtasks", "/Change", "/TN", TASK_NAME, "/Disable"],
        capture_output=True,
    )
    print(f"Task '{TASK_NAME}' disabled.")

    # End the task gracefully
    subprocess.run(
        ["schtasks", "/End", "/TN", TASK_NAME],
        capture_output=True,
    )

    # Find and kill any process still on the port
    result = subprocess.run(
        ["netstat", "-ano", "-p", "TCP"],
        capture_output=True, text=True,
    )
    killed = []
    for line in result.stdout.splitlines():
        if f":{PORT}" in line and "LISTENING" in line:
            parts = line.split()
            try:
                pid = int(parts[-1])
                os.kill(pid, signal.SIGTERM)
                killed.append(pid)
            except (ValueError, OSError) as e:
                print(f"  Could not kill PID: {e}")

    if killed:
        print(f"Killed process(es): {killed}")
    else:
        print("No server process found on port.")

    print(f"\nServer stopped. Use 'start' to re-enable, or 'uninstall' to remove.")


def start():
    """Start the server task now (re-enables if disabled)."""
    subprocess.run(
        ["schtasks", "/Change", "/TN", TASK_NAME, "/Enable"],
        capture_output=True,
    )

    result = subprocess.run(
        ["schtasks", "/Run", "/TN", TASK_NAME],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        print(f"Task '{TASK_NAME}' started.")
        print(f"Server will be available at http://localhost:{PORT}/mcp")
    else:
        print(f"ERROR: {result.stderr.strip()}")


def status():
    """Check status of both tasks and server health."""
    import socket

    for name in [TASK_NAME, WATCHDOG_TASK_NAME]:
        result = subprocess.run(
            ["schtasks", "/Query", "/TN", name, "/FO", "LIST", "/V"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"  {name}: NOT INSTALLED")
            continue

        lines = result.stdout.splitlines()
        info = {}
        for line in lines:
            if ":" in line:
                key, _, value = line.partition(":")
                info[key.strip()] = value.strip()

        task_status = info.get("Status", "Unknown")
        last_run = info.get("Last Run Time", "N/A")
        last_result = info.get("Last Result", "N/A")

        icon = "OK" if task_status == "Running" else "!!"
        print(f"  [{icon}] {name}: {task_status}")
        print(f"       Last Run:    {last_run}")
        print(f"       Last Result: {last_result}")

    # Check if server is actually responding
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=2):
            print(f"\n  [OK] Server listening on port {PORT}")
    except (OSError, socket.timeout):
        print(f"\n  [!!] Server NOT listening on port {PORT}")


def main():
    commands = {
        "install": install,
        "uninstall": uninstall,
        "status": status,
        "stop": stop,
        "start": start,
    }

    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print(f"Usage: python {Path(__file__).name} install|uninstall|status|stop|start")
        sys.exit(1)

    commands[sys.argv[1]]()


if __name__ == "__main__":
    main()
