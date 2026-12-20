[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateSet('tick', 'tick-1531', 'daily-lake', 'eod-promotion', 'evening-intel', 'cctv-evening', 'bots-morning-0820', 'bots-intraday-1030', 'bots-intraday-1330', 'bots-postclose-1515', 'bots-postclose-1545', 'premarket-health-0810', 'auction-0926', 'dashboard-server')] # CHANGED
    [string]$Mode
)

$ErrorActionPreference = 'Stop'
$root = 'D:\Orca\tapelock'
$python = 'D:\Anaconda\python.exe'
$env:PYTHONPATH = $root
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:GIT_TERMINAL_PROMPT = '0'
$env:TQDM_DISABLE = '1'   # keep progress bars out of the scheduled-task log
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$dashboard = Join-Path $root 'data\dashboard.html'
$pagesRepo = Join-Path $env:LOCALAPPDATA 'TapeLock\gh_pages_repo'
$pagesRemote = 'https://github.com/Wilson1030/TapeLock.git'
$pagesBranch = 'gh-pages'
$logDir = Join-Path $root 'data\logs'
$bjtOffset = [TimeSpan]::FromHours(8)
$today = [DateTimeOffset]::UtcNow.ToOffset($bjtOffset).ToString('yyyy-MM-dd')
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "scheduler_$today.log"
$publishMarker = Join-Path $logDir 'last_published.sha256'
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
    $remote = & git -C $pagesRepo remote get-url origin
    if ($LASTEXITCODE -ne 0 -or $remote -ne $pagesRemote) {
        throw "The Pages checkout must point to $pagesRemote."
    }
    $branch = & git -C $pagesRepo symbolic-ref --short HEAD # CHANGED
    if ($LASTEXITCODE -ne 0 -or $branch -ne $pagesBranch) { # CHANGED
        return # Let the publisher switch branches under its lock. # CHANGED
    }
    $fetchRefspec = "+refs/heads/${pagesBranch}:refs/remotes/origin/${pagesBranch}" # CHANGED
    $ErrorActionPreference = 'Continue'
    & git -C $pagesRepo fetch origin $fetchRefspec 2>&1 | Out-Null # CHANGED
    $fetchExit = $LASTEXITCODE
    if ($fetchExit -ne 0) {
        & git -C $pagesRepo -c http.proxy= -c https.proxy= fetch origin $fetchRefspec 2>&1 | Out-Null # CHANGED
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
        $htmlHash = (Get-FileHash -LiteralPath $dashboard -Algorithm SHA256).Hash
        $lastHash = ''
        if (Test-Path -LiteralPath $publishMarker -PathType Leaf) {
            $lastHash = (Get-Content -LiteralPath $publishMarker -Raw).Trim()
        }
        if ($htmlHash -eq $lastHash) {
            # Skip no-op GitHub pushes: identical HTML is already published.
            Write-RunLog 'Dashboard HTML unchanged since the last publish; skipping GitHub push.'
            return
        }
        try {
            Sync-PagesRepo
            Invoke-TapeLock @('publish', '--html', $dashboard, '--repo-dir', $pagesRepo,
                '--remote-url', $pagesRemote, '--branch', $pagesBranch, '--force')
            Set-Content -LiteralPath $publishMarker -Value $htmlHash -Encoding ASCII
        } catch {
            # A transient push timeout must not fail the trading/lake run.
            Write-RunLog ("Publish degraded to warning: " + [string]$_)
        }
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
        }
        'tick-1531' {
            # 15:31 tick: settle the 15:30 window on official EOD closes (lake deferred to 18:05).
            Invoke-TapeLock @('schedule', '--step', 'postclose_1530', '--trade-date', $today, '--defer-lake')
        }
        'daily-lake' {
            Invoke-TapeLock @('lake', '--daily')
            # Chain the 18:30 EOD promotion check right after a successful same-date lake commit
            # (the 22:15 fallback trigger covers a delayed or retried lake run).
            Invoke-TapeLock @('schedule', '--step', 'eod_promotion_1830', '--trade-date', $today, '--defer-lake')
        }
        'premarket-health-0810' {
            # 08:10 pre-market self-test probe before the 08:20/08:45 windows.
            Invoke-TapeLock @('health-check', '--trade-date', $today)
        }
        'auction-0926' {
            # 09:26 opening-auction snapshot (prices, gaps, volume surge) into intel_auction_snapshots.
            Invoke-TapeLock @('schedule', '--step', 'auction_0926', '--trade-date', $today)
        }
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
        'bots-postclose-1545' { Invoke-TapeLock @('bots', '--window', 'postclose_1545', '--trade-date', $today) }
        'dashboard-server' {
            # Skip starting a second server when an existing one already answers /healthz.
            $healthy = $false
            try {
                $resp = Invoke-WebRequest -Uri 'http://127.0.0.1:8780/healthz' -TimeoutSec 3 -UseBasicParsing
                $healthy = ($resp.StatusCode -eq 200)
            } catch {
                $healthy = $false
            }
            if ($healthy) {
                Write-RunLog 'dashboard-server already healthy on 127.0.0.1:8780; skipping start.'
                return
            }
            Invoke-TapeLock @('dashboard', '--serve')
        }
    }
    if ($Mode -ne 'cctv-evening' -and $Mode -ne 'dashboard-server' -and $Mode -ne 'premarket-health-0810') { Publish-Dashboard } # CHANGED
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
