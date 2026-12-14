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
            (('11:30', '18:30' | ForEach-Object { New-CalendarTriggerXml $saturday $_ $weekends }) -join '')
        )
    }
    @{
        Name = 'TapeLock_Daily_Lake_Ingest'
        Mode = 'daily-lake'
        Triggers = ('18:05', '20:05' | ForEach-Object { New-CalendarTriggerXml $monday $_ $weekdays }) -join ''
    }
    @{
        Name = 'TapeLock_EOD_Promotion'
        Mode = 'eod-promotion'
        Triggers = ('18:30', '20:45' | ForEach-Object { New-CalendarTriggerXml $monday $_ $weekdays }) -join ''
    }
    @{
        Name = 'TapeLock_Evening_Intel'
        Mode = 'evening-intel'
        Triggers = ('19:45', '20:45' | ForEach-Object { New-CalendarTriggerXml $bjtDate $_ $everyDay }) -join ''
    }
    @{
        Name = 'TapeLock_CCTV_Evening'
        Mode = 'cctv-evening'
        Triggers = New-CalendarTriggerXml $bjtDate '21:30' $everyDay -Repeat -Interval 'PT20M' -Duration 'PT2H1M' # CHANGED
    }
)

foreach ($task in $tasks) {
    if ($CctvOnly -and $task.Mode -ne 'cctv-evening') { continue } # CHANGED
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
    if ($DryRun) {
        Write-Output ("{0} {1} {2}" -f $task.Name, $actionArguments, $task.Triggers)
    } else {
        Register-ScheduledTask -TaskName $task.Name -Xml $definition.OuterXml -Force | Out-Null
        Write-Output ("Registered {0}" -f $task.Name)
    }
}
