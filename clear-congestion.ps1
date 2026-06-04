$ErrorActionPreference = "Stop"

Write-Host "Clearing congestion profile on linux-device (eth0)..."
docker compose exec -T linux-device sh -lc "tc qdisc del dev eth0 root || true"

Write-Host "Congestion profile cleared."
Write-Host "Wait 45-90 seconds, then re-check:"
Write-Host "  curl http://localhost:8000/metrics | findstr qos_congestion_detected"
