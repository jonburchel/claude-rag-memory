# CopilotMemoryServer Watchdog
# Health-checks the memory MCP server and restarts if unresponsive.

$logFile = "F:\home\claude-rag-memory\logs\watchdog.log"
$taskName = "CopilotMemoryServer"
$port = 5123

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
