param(
    [int]$Port = 9222,
    [string]$UserDataDir = "$env:LOCALAPPDATA\JudgeDebugChrome",
    [string]$Url = "https://judge.buaa.edu.cn/assignment/programList.jsp?proNum=2&assignID=2172"
)

$ErrorActionPreference = "Stop"

function Get-ChromePath {
    $candidates = @(
        $env:CHROME_PATH,
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
    )

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return $candidate
        }
    }

    throw "Chrome was not found. Set CHROME_PATH to chrome.exe and retry."
}

function Test-CdpPort {
    param([int]$Port)

    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/version" -TimeoutSec 1 | Out-Null
        return $true
    } catch {
        return $false
    }
}

function Test-TcpPort {
    param([int]$Port)

    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne(250, $false)) {
            return $false
        }
        $client.EndConnect($async)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Open-CdpTab {
    param(
        [int]$Port,
        [string]$Url
    )

    try {
        $encodedUrl = [System.Uri]::EscapeDataString($Url)
        Invoke-RestMethod -Method Put -Uri "http://127.0.0.1:$Port/json/new?$encodedUrl" -TimeoutSec 2 | Out-Null
    } catch {
        Write-Host "Debug Chrome is already running. Open this URL in that window if it did not appear:"
        Write-Host $Url
    }
}

if (Test-CdpPort -Port $Port) {
    Write-Host "Chrome debugging is already available at http://127.0.0.1:$Port"
    Open-CdpTab -Port $Port -Url $Url
    exit 0
}

if (Test-TcpPort -Port $Port) {
    throw "Port $Port is already in use but is not a Chrome DevTools endpoint. Retry with -Port 9223, then set JUDGE_CDP_URL=http://127.0.0.1:9223 before running judge-submit."
}

$chromePath = Get-ChromePath
New-Item -ItemType Directory -Force -Path $UserDataDir | Out-Null

$args = @(
    "--remote-debugging-port=$Port",
    "--user-data-dir=$UserDataDir",
    "--no-first-run",
    "--no-default-browser-check",
    $Url
)

Start-Process -FilePath $chromePath -ArgumentList $args

for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    if (Test-CdpPort -Port $Port) {
        Write-Host "Chrome debugging is ready at http://127.0.0.1:$Port"
        Write-Host "Profile: $UserDataDir"
        Write-Host "Log in to BUAA Judge in this Chrome window before submitting."
        exit 0
    }
}

throw "Chrome started, but http://127.0.0.1:$Port did not become available."
