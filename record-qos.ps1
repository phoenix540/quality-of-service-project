param(
    [int]$DurationMinutes = 20,
    [int]$IntervalSeconds = 15,
    [string]$OutFile = ".\qos-log.jsonl"
)

$ErrorActionPreference = "Stop"

if ($DurationMinutes -lt 1) {
    throw "DurationMinutes must be >= 1"
}
if ($IntervalSeconds -lt 1) {
    throw "IntervalSeconds must be >= 1"
}

$iterations = [Math]::Ceiling(($DurationMinutes * 60) / $IntervalSeconds)
$outPath = (Resolve-Path (Split-Path -Parent $OutFile) -ErrorAction SilentlyContinue)
if (-not $outPath) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $OutFile) -Force | Out-Null
}

Write-Host "Recording QoS snapshots..."
Write-Host "Duration: $DurationMinutes min | Interval: $IntervalSeconds s"
Write-Host "Output: $OutFile"

for ($i = 1; $i -le $iterations; $i++) {
    $ts = Get-Date -Format 
    try {
        $json = (Invoke-WebRequest -UseBasicParsing "http://localhost:8000/congestion" -TimeoutSec 8).Content
        "$ts`t$json" | Out-File -FilePath $OutFile -Append -Encoding utf8
        Write-Host "[$i/$iterations] logged $ts"
    }
    catch {
        $err = $_.Exception.Message.Replace("`r", " ").Replace("`n", " ")
        "$ts`t{""status"":""error"",""message"":""$err""}" | Out-File -FilePath $OutFile -Append -Encoding utf8
        Write-Host "[$i/$iterations] error at $ts"
    }
    if ($i -lt $iterations) {
        Start-Sleep -Seconds $IntervalSeconds
    }
}

Write-Host "Done. Log saved to $OutFile"
