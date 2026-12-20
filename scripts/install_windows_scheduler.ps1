[CmdletBinding()]
param([switch]$DryRun, [switch]$CctvOnly) # CHANGED

$ErrorActionPreference = 'Stop'
$root = 'D:\Orca\tapelock'
$runner = Join-Path $root 'scripts\run_daily_tick.ps1'
$launcher = Join-Path $root 'scripts\launch_hidden.vbs'
$powershell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
# Task Scheduler actions must start wscript.exe with launch_hidden.vbs so no console
# window is ever displayed; launch_hidden.vbs runs the PowerShell runner hidden.
$wscript = Join-Path $env:SystemRoot 'System32\wscript.exe'
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$bjtDate = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(8)).Date
$monday = $bjtDate.AddDays(-(([int]$bjtDate.DayOfWeek + 6) % 7))
$saturday = $monday.AddDays(5)
$weekdays = '<ScheduleByWeek><DaysOfWeek><Monday/><Tuesday/><Wednesday/><Thursday/><Friday/></DaysOfWeek><WeeksInterval>1</WeeksInterval></ScheduleByWeek>'
$weekends = '<ScheduleByWeek><DaysOfWeek><Saturday/><Sunday/></DaysOfWeek><WeeksInterval>1</WeeksInterval></ScheduleByWeek>'
$everyDay = '<ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>'

function New-CalendarTriggerXml {
    param([datetime]$Date, [string]$Time, [string]$Schedule, [switch]$Repeat, [string]$Interval = 'PT15M', [string]$Duration = 'PT7H20M') # CHANGED

    $start = $Date.ToString('yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture) + "T${Time}:00+08:00"
    $repetition = if ($Repeat) {
        "<Repetition><Interval>$Interval</Interval><Duration>$Duration</Duration><StopAtDurationEnd>false</StopAtDurationEnd></Repetition>"
    }
    "<CalendarTrigger>$repetition<StartBoundary>$start</StartBoundary><Enabled>true</Enabled>$Schedule</CalendarTrigger>"
}

$tasks = @(
    @{
        Name = 'TapeLock_Intraday_Tick'
        Mode = 'tick'
        Triggers = (
            (New-CalendarTriggerXml $monday '08:40' $weekdays -Repeat) +
            (New-CalendarTriggerXml $monday '09:31' $weekdays) +
            (New-CalendarTriggerXml $monday '15:31' $weekdays) +
            (('11:30', '18:30' | ForEach-Object { New-CalendarTriggerXml $saturday $_ $weekends }) -join '')
        )
    }
    @{
        Name = 'TapeLock_Premarket_Health'
        Mode = 'premarket-health-0810'
        Triggers = New-CalendarTriggerXml $monday '08:10' $weekdays
    }
    @{
        Name = 'TapeLock_Auction_0926'
        Mode = 'auction-0926'
        Triggers = New-CalendarTriggerXml $monday '09:26' $weekdays
    }
    @{
        Name = 'TapeLock_Daily_Lake_Ingest'
        Mode = 'daily-lake'
        # 18:05 lake commit chains the 18:30 EOD promotion; 22:15 is the delayed fallback.
        Triggers = ('18:05', '20:05', '22:15' | ForEach-Object { New-CalendarTriggerXml $monday $_ $weekdays }) -join ''
    }
    @{
        Name = 'TapeLock_EOD_Promotion'
        Mode = 'eod-promotion'
        # 18:30 primary, 20:45 retry, 22:25 fallback (staggered 10m after 22:15 daily-lake);
        # evening-intel moved to 20:35 so the old 20:45 collision (eod + evening intel) is staggered.
        Triggers = ('18:30', '20:45', '22:25' | ForEach-Object { New-CalendarTriggerXml $monday $_ $weekdays }) -join ''
    }
    @{
        Name = 'TapeLock_Evening_Intel'
        Mode = 'evening-intel'
        Triggers = ('19:45', '20:35' | ForEach-Object { New-CalendarTriggerXml $bjtDate $_ $everyDay }) -join ''
    }
    @{
        Name = 'TapeLock_CCTV_Evening'
        Mode = 'cctv-evening'
        Triggers = New-CalendarTriggerXml $bjtDate '21:30' $everyDay -Repeat -Interval 'PT20M' -Duration 'PT2H1M' # CHANGED
    }
    @{
        Name = 'TapeLock_Bots_Morning_0820'
        Mode = 'bots-morning-0820'
        Triggers = New-CalendarTriggerXml $monday '08:20' $weekdays
    }
    @{
        Name = 'TapeLock_Bots_Intraday_1030'
        Mode = 'bots-intraday-1030'
        Triggers = New-CalendarTriggerXml $monday '10:30' $weekdays
    }
    @{
        Name = 'TapeLock_Bots_Intraday_1330'
        Mode = 'bots-intraday-1330'
        Triggers = New-CalendarTriggerXml $monday '13:30' $weekdays
    }
    @{
        Name = 'TapeLock_Bots_Postclose_1545'
        Mode = 'bots-postclose-1545'
        Triggers = New-CalendarTriggerXml $monday '15:45' $weekdays
    }
    @{
        Name = 'TapeLock_Dashboard_Server'
        Mode = 'dashboard-server'
        Triggers = New-CalendarTriggerXml $bjtDate '00:00' $everyDay
        MultipleInstances = 'IgnoreNew'
        ExecutionTimeLimit = 'PT0S'
    }
)

foreach ($task in $tasks) {
    if ($CctvOnly -and $task.Mode -ne 'cctv-evening') { continue } # CHANGED
    # Windows PowerShell 5.1 lacks the PS7 null-coalescing operator: resolve defaults explicitly.
    $multiInstances = 'Queue'
    if ($null -ne $task['MultipleInstances']) { $multiInstances = [string]$task['MultipleInstances'] }
    $execTimeLimit = 'PT4H'
    if ($null -ne $task['ExecutionTimeLimit']) { $execTimeLimit = [string]$task['ExecutionTimeLimit'] }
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
    <MultipleInstancesPolicy>$multiInstances</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>$execTimeLimit</ExecutionTimeLimit>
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
    if ($DryRun) {
        Write-Output ("{0} {1} {2}" -f $task.Name, $actionArguments, $task.Triggers)
    } else {
        Register-ScheduledTask -TaskName $task.Name -Xml $definition.OuterXml -Force | Out-Null
        Write-Output ("Registered {0}" -f $task.Name)
    }
}
