"""Windows Task Scheduler service wrapper for the conversation watcher.

Registers/unregisters the watcher as a scheduled task that starts on logon
and restarts on failure. No external dependencies required.

Usage:
    python service.py install     # Create the scheduled task
    python service.py uninstall   # Remove the scheduled task
    python service.py status      # Check task status
"""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TASK_NAME = "CopilotMemoryWatcher"
BASE_DIR = Path(__file__).resolve().parent
PYTHON_EXE = BASE_DIR / ".venv" / "Scripts" / "python.exe"
WATCHER_SCRIPT = BASE_DIR / "watcher.py"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "watcher.log"


def _build_task_xml() -> str:
    """Build a Task Scheduler XML definition.

    Using XML import instead of bare schtasks flags gives us access to
    restart-on-failure settings that aren't exposed on the command line.
    """
    xml = f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Watches Copilot CLI sessions and ingests conversations into the memory store.</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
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
      <Arguments>"{WATCHER_SCRIPT}" --watch</Arguments>
      <WorkingDirectory>{BASE_DIR}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>"""
    return xml


def install():
    """Create the scheduled task via XML import."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Remove existing task first (ignore errors if it doesn't exist)
    subprocess.run(
        ["schtasks", "/Delete", "/TN", TASK_NAME, "/F"],
        capture_output=True,
    )

    # Write XML to a temp file, import it, then clean up
    xml_path = BASE_DIR / f"_task_{TASK_NAME}.xml"
    xml_path.write_text(_build_task_xml(), encoding="utf-16")

    try:
        result = subprocess.run(
            ["schtasks", "/Create", "/TN", TASK_NAME, "/XML", str(xml_path)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"ERROR: Failed to create task.\n{result.stderr.strip()}")
            sys.exit(1)

        print(f"Task '{TASK_NAME}' installed successfully.")
        print(f"  Python:  {PYTHON_EXE}")
        print(f"  Script:  {WATCHER_SCRIPT} --watch")
        print(f"  WorkDir: {BASE_DIR}")
        print(f"  Logs:    {LOG_DIR}\\")
        print()
        print("The watcher will start automatically on next logon.")
        print("To start it now:  schtasks /Run /TN CopilotMemoryWatcher")
    finally:
        xml_path.unlink(missing_ok=True)


def uninstall():
    """Remove the scheduled task."""
    result = subprocess.run(
        ["schtasks", "/Delete", "/TN", TASK_NAME, "/F"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if "cannot find" in result.stderr.lower() or "cannot find" in result.stdout.lower():
            print(f"Task '{TASK_NAME}' does not exist.")
        else:
            print(f"ERROR: {result.stderr.strip()}")
            sys.exit(1)
    else:
        print(f"Task '{TASK_NAME}' removed.")


def status():
    """Check whether the task exists and its current state."""
    result = subprocess.run(
        ["schtasks", "/Query", "/TN", TASK_NAME, "/FO", "LIST", "/V"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"Task '{TASK_NAME}' is not installed.")
        return

    # Parse key fields from the verbose list output
    lines = result.stdout.splitlines()
    info = {}
    for line in lines:
        if ":" in line:
            key, _, value = line.partition(":")
            info[key.strip()] = value.strip()

    task_status = info.get("Status", "Unknown")
    last_run = info.get("Last Run Time", "N/A")
    last_result = info.get("Last Result", "N/A")
    next_run = info.get("Next Run Time", "N/A")

    print(f"Task '{TASK_NAME}'")
    print(f"  Status:      {task_status}")
    print(f"  Last Run:    {last_run}")
    print(f"  Last Result: {last_result}")
    print(f"  Next Run:    {next_run}")


def main():
    commands = {"install": install, "uninstall": uninstall, "status": status}

    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print(f"Usage: python {Path(__file__).name} install|uninstall|status")
        sys.exit(1)

    commands[sys.argv[1]]()


if __name__ == "__main__":
    main()
