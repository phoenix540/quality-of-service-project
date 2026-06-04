$ErrorActionPreference = "Stop"

Write-Host "Applying congestion profile on linux-device (eth0)..."
docker compose exec -T linux-device sh -lc "tc qdisc replace dev eth0 root netem delay 120ms 30ms loss 4% rate 2mbit"

Write-Host "Congestion profile active."
Write-Host "Tip: wait 45-90 seconds for Prometheus + qos-service analysis loop."
Write-Host "Check with:"
Write-Host "  curl http://localhost:8000/metrics | findstr qos_congestion"
Write-Host "  curl http://localhost:8000/metrics | findstr qos_risk_score"
