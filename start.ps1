# Detect active Wi-Fi adapter IP 
$ip = $null

$excludePatterns = @("VMware", "VirtualBox", "Hyper-V", "vEthernet", "Loopback", "Bluetooth", "TAP", "Tunnel")

# Priority 1: Wi-Fi adapter
$wifiAdapter = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object {
        ($_.InterfaceAlias -like "*Wi-Fi*" -or $_.InterfaceAlias -like "*Wireless*") -and
        $_.IPAddress -notlike "169.254.*" -and
        $_.IPAddress -ne "127.0.0.1"
    } | Select-Object -First 1

if ($wifiAdapter) {
    $ip = $wifiAdapter.IPAddress
    Write-Host "Detected Wi-Fi adapter: $($wifiAdapter.InterfaceAlias) -> $ip"
} else {
    # Priority 2: any physical DHCP adapter, excluding virtual ones
    $physicalAdapter = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object {
            $_.PrefixOrigin -eq "Dhcp" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.IPAddress -ne "127.0.0.1"
        } | Where-Object {
            $alias = $_.InterfaceAlias
            -not ($excludePatterns | Where-Object { $alias -like "*$_*" })
        } | Select-Object -First 1

    if ($physicalAdapter) {
        $ip = $physicalAdapter.IPAddress
        Write-Host "Using adapter: $($physicalAdapter.InterfaceAlias) -> $ip"
    }
}

if (-not $ip) {
    Write-Error "Could not detect a physical network adapter. Set HOST_SUBNET manually in .env (e.g. HOST_SUBNET=192.168.1.0/24)"
    exit 1
}

$subnet = ($ip -replace '\.\d+$', '.0') + "/24"
Write-Host "Subnet: $subnet"

# Persist to .env — preserve all existing keys, only update HOST_SUBNET
$envFile = Join-Path $PSScriptRoot ".env"
$envLines = @{}
if (Test-Path $envFile) {
    foreach ($line in [System.IO.File]::ReadAllLines($envFile)) {
        if ($line -match "^([^#=]+)=(.*)$") {
            $envLines[$Matches[1].Trim()] = $Matches[2].Trim()
        }
    }
}
$envLines["HOST_SUBNET"] = $subnet
$envContent = ($envLines.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join "`n"
[System.IO.File]::WriteAllText($envFile, $envContent + "`n", [System.Text.Encoding]::ASCII)

# Also set in current shell so docker-compose picks it up immediately
$env:HOST_SUBNET = $subnet
Write-Host "HOST_SUBNET=$subnet set for this session"

docker compose down
docker compose up --build -d prometheus alertmanager snmp-exporter blackbox-exporter linux-device qos-service report-service traffic-classifier ran-service discovery-service
