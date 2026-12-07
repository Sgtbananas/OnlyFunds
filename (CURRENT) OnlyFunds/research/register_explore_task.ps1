<#
Register (or refresh) the nightly exploration research run as a Windows Task Scheduler task.
Research only: the task runs `research\auto_explore_task.py`, which starts `auto_explore.py run-cycle` as a child
(pre-2025 daily files already on disk; no network, no orders, no keys), keeps a log and a run journal, and
writes `state\research_auto\task\HEALTH_LATEST.json`.

  powershell -NoProfile -ExecutionPolicy Bypass -File research\register_explore_task.ps1            # register
  powershell -NoProfile -ExecutionPolicy Bypass -File research\register_explore_task.ps1 -Remove    # remove (records untouched)

If a point-in-time top-50 universe has been built (`state\research_auto_top50\UNIVERSE.json`, from
`research\build_universe.py`), the task gets a second action that runs the same wrapper on that universe right
after the first, with its own state folder and a smaller budget (500 trials; its weekly recomputation is slower).

The trigger is pinned to 01:00 UTC, half an hour after the shadow update, so it does not drift with local
daylight saving. A missed run (PC off or asleep) runs as soon as possible. The task runs only while the user is
logged on, with a 12-hour limit; a second instance is never started.
#>
param([switch]$Remove)
$ErrorActionPreference = "Stop"
$App = Split-Path -Parent $PSScriptRoot
$TaskPath = "\OnlyFunds\"
$TaskName = "OF2 Exploration Research Nightly"
if ($Remove) {
    Unregister-ScheduledTask -TaskPath $TaskPath -TaskName $TaskName -Confirm:$false
    "removed $TaskPath$TaskName (records untouched)"
    exit 0
}
$py = (Get-Command python.exe).Source
$pyw = Join-Path (Split-Path $py) "pythonw.exe"
$actions = @(New-ScheduledTaskAction -Execute $pyw -Argument "`"$App\research\auto_explore_task.py`"" -WorkingDirectory $App)
$Top50State = Join-Path $App "state\research_auto_top50"
$Top50Universe = Join-Path $Top50State "UNIVERSE.json"
if (Test-Path -LiteralPath $Top50Universe) {
    $actions += New-ScheduledTaskAction -Execute $pyw -WorkingDirectory $App -Argument `
        "`"$App\research\auto_explore_task.py`" --state-dir `"$Top50State`" --universe-file `"$Top50Universe`" --budget 500"
}
$action = $actions
$trigger = New-ScheduledTaskTrigger -Daily -At (Get-Date)
$trigger.StartBoundary = [DateTime]::UtcNow.Date.ToString("yyyy-MM-dd") + "T01:00:00Z"   # UTC-pinned
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 12) `
    -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskPath $TaskPath -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "OnlyFunds 2 nightly EXPLORATION research on pre-2025 data (research only; offline; no orders)." -Force | Out-Null
$t = Get-ScheduledTask -TaskPath $TaskPath -TaskName $TaskName
"registered $TaskPath$TaskName daily, trigger $($t.Triggers[0].StartBoundary) (01:00 UTC), actions: $($t.Actions.Count) (25 coins$(if ($t.Actions.Count -gt 1) { ' + top 50' }))"
