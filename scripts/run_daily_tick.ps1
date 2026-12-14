[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateSet('tick', 'daily-lake', 'eod-promotion', 'evening-intel', 'cctv-evening', 'bots-morning-0820', 'bots-intraday-1030', 'bots-intraday-1330', 'bots-postclose-1515', 'dashboard-server')] # CHANGED
    [string]$Mode
)

$ErrorActionPreference = 'Stop'
$root = 'D:\Orca\tapelock'
$python = 'D:\Anaconda\python.exe'
$env:PYTHONPATH = $root
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:GIT_TERMINAL_PROMPT = '0'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$dashboard = Join-Path $root 'data\dashboard.html'
$pagesRepo = 'C:\Users\gx293\AppData\Local\TapeLock\gh_pages_repo'
$pagesRemote = 'https://github.com/Wilson1030/TapeLock.git'
$pagesBranch = 'gh-pages'
$logDir = Join-Path $root 'data\logs'
$bjtOffset = [TimeSpan]::FromHours(8)
$today = [DateTimeOffset]::UtcNow.ToOffset($bjtOffset).ToString('yyyy-MM-dd')
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "scheduler_$today.log"
$logMutex = [Threading.Mutex]::new($false, 'Local\TapeLock.Scheduler.Log')
$publishMutex = [Threading.Mutex]::new($false, 'Local\TapeLock.Scheduler.Publish')

function Enter-TapeLockMutex {
    param([Threading.Mutex]$Mutex)
    try {
        if (-not $Mutex.WaitOne([TimeSpan]::FromMinutes(5))) {
            throw 'Timed out waiting for another TapeLock scheduled process.'
        }
    } catch [Threading.AbandonedMutexException] {
        # Windows transfers ownership to this process when the previous owner exits.
    }
}

function Write-RunLog {
    param([string]$Message)
    $timestamp = [DateTimeOffset]::UtcNow.ToOffset($bjtOffset).ToString('o')
    Enter-TapeLockMutex $logMutex
    try {
        Add-Content -LiteralPath $logFile -Value "$timestamp [$Mode] $Message" -Encoding UTF8
    } finally {
        $logMutex.ReleaseMutex()
    }
}

function Invoke-TapeLock {
    param([string[]]$Arguments)
    Write-RunLog ("tapelock " + ($Arguments -join ' '))
    # Native stderr is also logged. The executable's exit code determines failure.
    $ErrorActionPreference = 'Continue'
    & $python -m tapelock.cli @Arguments 2>&1 | ForEach-Object { Write-RunLog ([string]$_) }
    $result = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($result -ne 0) {
        throw "tapelock $($Arguments[0]) exited with code $result."
    }
}

function Sync-PagesRepo {
    if (-not (Test-Path -LiteralPath (Join-Path $pagesRepo '.git'))) {
        return
    }
    $branch = & git -C $pagesRepo symbolic-ref --short HEAD
    if ($LASTEXITCODE -ne 0 -or $branch -ne $pagesBranch) {
        throw "The Pages checkout must be on the $pagesBranch branch."
    }
    $remote = & git -C $pagesRepo remote get-url origin
    if ($LASTEXITCODE -ne 0 -or $remote -ne $pagesRemote) {
        throw "The Pages checkout must point to $pagesRemote."
    }
    $ErrorActionPreference = 'Continue'
    & git -C $pagesRepo fetch origin $pagesBranch 2>&1 | Out-Null
    $fetchExit = $LASTEXITCODE
    if ($fetchExit -ne 0) {
        & git -C $pagesRepo -c http.proxy= -c https.proxy= fetch origin $pagesBranch 2>&1 | Out-Null
        $fetchExit = $LASTEXITCODE
    }
    if ($fetchExit -eq 0) {
        & git -C $pagesRepo rev-parse --verify "origin/$pagesBranch" 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            & git -C $pagesRepo reset --hard "origin/$pagesBranch" 2>&1 | Out-Null
        }
    }
    $ErrorActionPreference = 'Stop'
}

function Publish-Dashboard {
    Enter-TapeLockMutex $publishMutex
    try {
        $dashboardArgs = @('dashboard', '--build', '--output', $dashboard, '--trade-date', $today)
        $preview = Join-Path $root "data\daily_cards\preview_0845_$today.json"
        $card = Join-Path $root "data\daily_cards\action_card_1440_$today.json"
        if (Test-Path -LiteralPath $preview -PathType Leaf) {
            $dashboardArgs += @('--preview-json', $preview)
        }
        if (Test-Path -LiteralPath $card -PathType Leaf) {
            $dashboardArgs += @('--card-json', $card)
        }
        Invoke-TapeLock $dashboardArgs
        Sync-PagesRepo
        Invoke-TapeLock @('publish', '--html', $dashboard, '--repo-dir', $pagesRepo,
            '--remote-url', $pagesRemote, '--branch', $pagesBranch, '--force')
    } finally {
        $publishMutex.ReleaseMutex()
    }
}

$exitCode = 0
Push-Location -LiteralPath $root
try {
    Write-RunLog 'Started.'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Python executable not found: $python"
    }
    $publishArgs = @(
        '--publish',
        '--publish-repo', $pagesRepo,
        '--publish-remote-url', $pagesRemote,
        '--publish-branch', $pagesBranch
    )
    switch ($Mode) {
        'tick' {
            Invoke-TapeLock @('schedule', '--tick', '--defer-lake')
            $simDb = 'D:\Orca\ashare_sim\data\sim_trading.db'
            if (Test-Path -LiteralPath $simDb -PathType Leaf) {
                Invoke-TapeLock @('migrate', '--source-db', $simDb)
            } else {
                Write-RunLog "Warning: source db not found, skipping migrate: $simDb"
            }
        }
        'daily-lake' { Invoke-TapeLock @('lake', '--daily') }
        'eod-promotion' {
            Invoke-TapeLock @('schedule', '--step', 'eod_promotion_1830', '--trade-date', $today)
        }
        'evening-intel' { Invoke-TapeLock @('intel', '--collect') }
        'cctv-evening' { # CHANGED
            Enter-TapeLockMutex $publishMutex
            try {
                Sync-PagesRepo
                Invoke-TapeLock (@('schedule', '--step', 'cctv_evening', '--trade-date', $today) + $publishArgs)
            } finally {
                $publishMutex.ReleaseMutex()
            }
        }
        'bots-morning-0820' { Invoke-TapeLock @('bots', '--window', 'morning_0820', '--trade-date', $today) }
        'bots-intraday-1030' { Invoke-TapeLock @('bots', '--window', 'intraday_1030', '--trade-date', $today) }
        'bots-intraday-1330' { Invoke-TapeLock @('bots', '--window', 'intraday_1330', '--trade-date', $today) }
        'bots-postclose-1515' { Invoke-TapeLock @('bots', '--window', 'postclose_1515', '--trade-date', $today) }
        'dashboard-server' { Invoke-TapeLock @('dashboard', '--serve') }
    }
    if ($Mode -ne 'cctv-evening' -and $Mode -ne 'dashboard-server') { Publish-Dashboard } # CHANGED
    Write-RunLog 'Completed.'
} catch {
    $exitCode = 1
    Write-RunLog ([string]$_)
    Write-Error -ErrorRecord $_ -ErrorAction Continue
} finally {
    Pop-Location
    $publishMutex.Dispose()
    $logMutex.Dispose()
}
exit $exitCode
