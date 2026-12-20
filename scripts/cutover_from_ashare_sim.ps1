[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Rollback,
    [string]$SourceDb = 'D:\Orca\ashare_sim\data\sim_trading.db',
    [string]$ShadowDb = 'D:\Orca\tapelock\data\shadow.db',
    [string]$BackupDir = 'D:\Orca\tapelock\data\backups'
)

$ErrorActionPreference = 'Stop'

$root = 'D:\Orca\tapelock'
$python = 'D:\Anaconda\python.exe'
$launcher = Join-Path $root 'scripts\launch_hidden.vbs'
$wscript = Join-Path $env:SystemRoot 'System32\wscript.exe'
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value

$bjtOffset = [TimeSpan]::FromHours(8)
$nowBjt = [DateTimeOffset]::UtcNow.ToOffset($bjtOffset)
$bjtDate = $nowBjt.Date
$monday = $bjtDate.AddDays(-(([int]$bjtDate.DayOfWeek + 6) % 7))
$weekdays = '<ScheduleByWeek><DaysOfWeek><Monday/><Tuesday/><Wednesday/><Thursday/><Friday/></DaysOfWeek><WeeksInterval>1</WeeksInterval></ScheduleByWeek>'
$everyDay = '<ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>'

$legacyTasks = @(
    'AShareSimScheduler',
    'AShareSim_Dashboard_Server',
    'AShareSim_Scheduler_Watchdog'
)

function New-CalendarTriggerXml {
    param(
        [datetime]$Date,
        [string]$Time,
        [string]$Schedule,
        [switch]$Repeat,
        [string]$Interval = 'PT15M',
        [string]$Duration = 'PT12H'
    )
    $start = $Date.ToString('yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture) + "T${Time}:00+08:00"
    $repetition = if ($Repeat) {
        "<Repetition><Interval>$Interval</Interval><Duration>$Duration</Duration><StopAtDurationEnd>false</StopAtDurationEnd></Repetition>"
    } else {
        ''
    }
    "<CalendarTrigger>$repetition<StartBoundary>$start</StartBoundary><Enabled>true</Enabled>$Schedule</CalendarTrigger>"
}

$tapeLockTasks = @(
    @{
        Name     = 'TapeLock_Bots_Morning_0820'
        Mode     = 'bots-morning-0820'
        Triggers = New-CalendarTriggerXml -Date $monday -Time '08:20' -Schedule $weekdays
    }
    @{
        Name     = 'TapeLock_Bots_Intraday_1030'
        Mode     = 'bots-intraday-1030'
        Triggers = New-CalendarTriggerXml -Date $monday -Time '10:30' -Schedule $weekdays
    }
    @{
        Name     = 'TapeLock_Bots_Intraday_1330'
        Mode     = 'bots-intraday-1330'
        Triggers = New-CalendarTriggerXml -Date $monday -Time '13:30' -Schedule $weekdays
    }
    @{
        Name     = 'TapeLock_Bots_Postclose_1515'
        Mode     = 'bots-postclose-1515'
        Triggers = New-CalendarTriggerXml -Date $monday -Time '15:15' -Schedule $weekdays
    }
    @{
        Name     = 'TapeLock_Dashboard_Server'
        Mode     = 'dashboard-server'
        Triggers = ("<LogonTrigger><Enabled>true</Enabled><UserId>$sid</UserId></LogonTrigger>" + (New-CalendarTriggerXml -Date $bjtDate -Time '08:00' -Schedule $everyDay))
    }
)

function Invoke-Step {
    param(
        [string]$Description,
        [scriptblock]$Action
    )
    if ($DryRun) {
        Write-Output "[DRY-RUN] $Description"
    } else {
        Write-Output "[CUTOVER] $Description"
        & $Action
    }
}

function Test-ScheduledTaskNotFoundError {
    param([System.Management.Automation.ErrorRecord]$ErrorRecord)
    if ($null -eq $ErrorRecord) { return $false }
    $cat = $ErrorRecord.CategoryInfo.Category
    if ($cat -eq [System.Management.Automation.ErrorCategory]::ObjectNotFound) {
        return $true
    }
    if ($cat -ne [System.Management.Automation.ErrorCategory]::NotSpecified) {
        return $false
    }
    $ex = $ErrorRecord.Exception
    while ($null -ne $ex) {
        if ($ex -is [Microsoft.Management.Infrastructure.CimException]) {
            if (($ex.StatusCode -eq 6) -or ([int]$ex.NativeErrorCode -eq 6)) {
                return $true
            }
        }
        $ex = $ex.InnerException
    }
    return $false
}

function Set-ScheduledTaskState {
    param(
        [string]$TaskName,
        [ValidateSet('Disable', 'Enable')]
        [string]$State
    )
    if ($DryRun) {
        if ($State -eq 'Disable') {
            Write-Output "[DRY-RUN] Stop and disable scheduled task: $TaskName"
        } else {
            Write-Output "[DRY-RUN] Enable scheduled task: $TaskName"
        }
        return
    }
    $existing = $null
    try {
        $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction Stop
    } catch {
        if (-not (Test-ScheduledTaskNotFoundError -ErrorRecord $_)) {
            throw
        }
    }
    if ($null -eq $existing) {
        Write-Output "[SKIP] Scheduled task not found: $TaskName"
        return
    }
    if ($State -eq 'Disable') {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction Stop | Out-Null
        Disable-ScheduledTask -TaskName $TaskName -ErrorAction Stop | Out-Null
        $script:disabledLegacyTasks += $TaskName
        Write-Output "[OK] Disabled scheduled task: $TaskName"
    } else {
        Enable-ScheduledTask -TaskName $TaskName -ErrorAction Stop | Out-Null
        Write-Output "[OK] Enabled scheduled task: $TaskName"
    }
}

$disabledLegacyTasks = @()

if ($Rollback) {
    Write-Output "=== TapeLock Cutover Rollback (DryRun=$DryRun) ==="
    foreach ($task in $tapeLockTasks) {
        Set-ScheduledTaskState -TaskName $task.Name -State 'Disable'
    }
    foreach ($legacyName in $legacyTasks) {
        Set-ScheduledTaskState -TaskName $legacyName -State 'Enable'
    }
    Write-Output "=== Rollback Complete ==="
    exit 0
}

Write-Output "=== TapeLock L5 Cutover from ashare_sim (DryRun=$DryRun) ==="

# 1. Register TapeLock native bot-window and dashboard scheduled tasks FIRST (atomic rollback on failure)
$registeredNewTasks = @()
try {
    foreach ($task in $tapeLockTasks) {
        $actionArguments = '"{0}" {1}' -f $launcher, $task.Mode
        [xml]$definition = @"
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers>$($task.Triggers)</Triggers>
  <Principals>
    <Principal id="TapeLock">
      <UserId>$sid</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>Queue</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT4H</ExecutionTimeLimit>
    <Hidden>true</Hidden>
  </Settings>
  <Actions Context="TapeLock">
    <Exec>
      <Command>$([Security.SecurityElement]::Escape($wscript))</Command>
      <Arguments>$([Security.SecurityElement]::Escape($actionArguments))</Arguments>
      <WorkingDirectory>$root</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@
        Invoke-Step -Description ("Register scheduled task {0} -> {1} {2}" -f $task.Name, $wscript, $actionArguments) -Action {
            Register-ScheduledTask -TaskName $task.Name -Xml $definition.OuterXml -Force | Out-Null
            $script:registeredNewTasks += $task.Name
            Write-Output ("[OK] Registered {0}" -f $task.Name)
        }
    }
} catch {
    Write-Warning ("Task registration failed ({0}); cleaning up partial TapeLock tasks and leaving legacy ashare_sim tasks untouched." -f $_)
    foreach ($newName in $registeredNewTasks) {
        if (-not $DryRun) {
            Unregister-ScheduledTask -TaskName $newName -Confirm:$false -ErrorAction SilentlyContinue
        }
    }
    throw
}

# 2. Quiesce/disable/stop legacy ashare_sim scheduled tasks and python/pythonw processes BEFORE backup & migration
$disabledLegacyTasks = @()
try {
    foreach ($legacyName in $legacyTasks) {
        Set-ScheduledTaskState -TaskName $legacyName -State 'Disable'
    }

    Invoke-Step -Description "Stop running ashare_sim python/pythonw processes (if any)" -Action {
        $procs = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object {
            ($_.Name -match '^pythonw?\.exe$') -and ($_.CommandLine -match 'ashare_sim')
        }
        foreach ($p in $procs) {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
            Write-Output ("[OK] Stopped ashare_sim process PID={0}" -f $p.ProcessId)
        }
    }
} catch {
    Write-Warning ("Legacy quiescing failed ({0}); rolling back newly registered TapeLock tasks and aborting before migration." -f $_)
    foreach ($legacyName in $disabledLegacyTasks) {
        try { Set-ScheduledTaskState -TaskName $legacyName -State 'Enable' } catch {}
    }
    foreach ($newName in $registeredNewTasks) {
        if (-not $DryRun) {
            Unregister-ScheduledTask -TaskName $newName -Confirm:$false -ErrorAction SilentlyContinue
        }
    }
    throw
}

# 3. Timestamped consistent SQLite online backup of shadow.db BEFORE migrate rewrites it
#    (Bug #16: the backup used to run after migration, so the pre-cutover image was lost).
$stamp = $nowBjt.ToString('yyyyMMdd_HHmmss', [Globalization.CultureInfo]::InvariantCulture)
$backupPath = Join-Path $BackupDir ("shadow_pre_cutover_{0}.db" -f $stamp)
Invoke-Step -Description "Online SQLite backup of '$ShadowDb' to '$backupPath'" -Action {
    if (-not (Test-Path -LiteralPath $ShadowDb -PathType Leaf)) {
        Write-Output "[SKIP] Shadow DB not found for backup (fresh cutover): $ShadowDb"
        return
    }
    New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
    $pyBackup = "import sqlite3, sys; src=sqlite3.connect(sys.argv[1]); dst=sqlite3.connect(sys.argv[2]); src.backup(dst); dst.close(); src.close()"
    & $python -c $pyBackup $ShadowDb $backupPath
    if ($LASTEXITCODE -ne 0) {
        throw "SQLite online backup failed with exit code $LASTEXITCODE"
    }
}

# 4. Final migration of ashare_sim trades/playbooks/reviews into TapeLock shadow.db
$migrateArgs = @('-m', 'tapelock.cli', 'migrate', '--source-db', $SourceDb, '--target-db', $ShadowDb)
Invoke-Step -Description ("Run final migration: $python " + ($migrateArgs -join ' ')) -Action {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Python executable not found: $python"
    }
    if (-not (Test-Path -LiteralPath $SourceDb -PathType Leaf)) {
        throw "Source ashare_sim DB not found: $SourceDb"
    }
    Push-Location -LiteralPath $root
    try {
        $env:PYTHONPATH = $root
        $env:PYTHONUTF8 = '1'
        & $python @migrateArgs
        if ($LASTEXITCODE -ne 0) {
            throw "tapelock migrate failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
}

Write-Output "=== Cutover Complete ==="
