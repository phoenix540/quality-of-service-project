import os
import socket
import ipaddress
import subprocess
import time
import requests
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed

TARGETS_FILE    = os.getenv("TARGETS_FILE", "/targets/blackbox_targets.yml")
PROMETHEUS_URL  = os.getenv("PROMETHEUS_URL", "http://prometheus:9090")
SCAN_INTERVAL   = int(os.getenv("SCAN_INTERVAL_SECONDS", "300"))
HOST_SUBNET     = os.getenv("HOST_SUBNET", "")          # override e.g. "10.0.1.0/24"
TCP_PROBE_PORTS = [22, 23, 25, 53, 80, 110, 143, 443, 993, 995, 3389, 8080, 8443]
CONNECT_TIMEOUT = 0.3   
PING_TIMEOUT    = 0.5     


# Network detection

def get_host_ip() -> str:
    """
    Resolve the Windows host's active internet-facing LAN IP.
    Uses gateway reachability to pick the right interface when multiple
    network adapters are present (e.g. Wi-Fi + Ethernet active at once).
    """
    try:
        infos = socket.getaddrinfo("host.docker.internal", None, socket.AF_INET)
        ips = list({i[4][0] for i in infos})
    except Exception:
        raise RuntimeError("Cannot resolve host.docker.internal")

    candidates = [
        ip for ip in ips
        if not ip.startswith("172.") and not ip.startswith("10.0.2.")
    ]

    if not candidates:
        raise RuntimeError("No suitable host IP found via host.docker.internal")

    # Pick the candidate whose gateway responds — identifies the active network
    for ip in candidates:
        gateway = str(ipaddress.IPv4Network(f"{ip}/24", strict=False).network_address + 1)
        if _icmp_up(gateway):
            return ip

    return candidates[0]


def derive_subnet(ip: str) -> str:
    return str(ipaddress.IPv4Network(f"{ip}/24", strict=False))


# Host probing

def _tcp_open(ip: str, port: int) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=CONNECT_TIMEOUT):
            return True
    except OSError:
        return False


#check if a device is up via ICMP ping.
def _icmp_up(ip: str) -> bool:
    result = subprocess.run(
        ["ping", "-c", "1", "-W", str(PING_TIMEOUT), ip],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _arp_scan(subnet: str) -> list[str]:
    """Use ARP to find devices that might not respond to ping.
    ARP table which is a cache of recent IP-to-MAC address mappings.
    """
    try:
        network = ipaddress.IPv4Network(subnet, strict=False)
        result = subprocess.run(
            ["arp", "-a"],
            capture_output=True,
            text=True,
            timeout=10
        )
        arp_entries = []
        for line in result.stdout.split('\n'):
            parts = line.split()
            if len(parts) >= 2:
                ip = parts[1].strip('()')
                try:
                    if ipaddress.IPv4Address(ip) in network:
                        arp_entries.append(ip)
                except ValueError:
                    pass
        return arp_entries
    except Exception:
        return []


def probe_host(ip: str) -> dict | None:
    if _icmp_up(ip):
        # Still scan TCP ports for device fingerprinting, but probe type is ICMP
        open_port = None
        for port in TCP_PROBE_PORTS:
            if _tcp_open(ip, port):
                open_port = port
                break
        return {"ip": ip, "port": open_port, "probe": "icmp"}

    # ICMP blocked — fall back to TCP
    for port in TCP_PROBE_PORTS:
        if _tcp_open(ip, port):
            return {"ip": ip, "port": port, "probe": "tcp"}

    return None


def scan_subnet(subnet: str, exclude_ip: str = "") -> list[dict]:
    """Scan all hosts in the subnet"""
    hosts = [str(h) for h in ipaddress.IPv4Network(subnet).hosts()
             if str(h) != exclude_ip]

    print(f"  Scanning {len(hosts)} addresses in {subnet} ...")
    arp_devices = _arp_scan(subnet)
    print(f"  Found {len(arp_devices)} devices in ARP table")  
    results = []
    with ThreadPoolExecutor(max_workers=64) as pool:
        futures = {pool.submit(probe_host, ip): ip for ip in hosts}
        for future in as_completed(futures):
            result = future.result()
            if result:
                results.append(result)
    for ip in arp_devices:
        if not any(r['ip'] == ip for r in results):
            results.append({"ip": ip, "port": None, "probe": "arp"})
            print(f"  Added {ip} from ARP table")

    results.sort(key=lambda r: ipaddress.IPv4Address(r["ip"]))
    return results


# Target file generation

def _labels_for(ip: str, gateway_ip: str, probe: str) -> dict:
    last_octet = ip.split(".")[-1]
    if ip == gateway_ip:
        labels = {
            "customer_id": "gateway",
            "zone": "local",
            "segment": "infrastructure",
            "traffic_class": "critical_app",
        }
    else:
        labels = {
            "customer_id": f"device-{last_octet}",
            "zone": "local",
            "segment": "residential",
            "traffic_class": "best_effort",
        }
    if probe == "icmp":
        labels["probe_module"] = "icmp"
    return labels


def build_targets(discovered: list[dict], gateway_ip: str) -> list[dict]:
    entries = []

    for device in discovered:
        ip    = device["ip"]
        probe = device["probe"]
        labels = _labels_for(ip, gateway_ip, probe)

        if probe == "tcp":
            target_str = f"{ip}:{device['port']}"
            if ip == gateway_ip:
                open_ports = [p for p in [80, 443] if _tcp_open(ip, p)]
                for port in open_ports:
                    entry_labels = dict(labels)
                    entry_labels["customer_id"] = f"gateway-{'https' if port == 443 else 'http'}"
                    entries.append({"targets": [f"{ip}:{port}"], "labels": entry_labels})
                if open_ports:
                    continue  # already added above
            entries.append({"targets": [target_str], "labels": labels})
        else:
            entries.append({"targets": [ip], "labels": labels})
    entries += [
        {
            "targets": ["8.8.8.8:443"],
            "labels": {
                "customer_id": "probe-google-dns",
                "zone": "internet",
                "segment": "infrastructure",
                "traffic_class": "best_effort",
                "probe_module": "tcp",
            },
        },
        {
            "targets": ["1.1.1.1:443"],
            "labels": {
                "customer_id": "probe-cloudflare-dns",
                "zone": "internet",
                "segment": "infrastructure",
                "traffic_class": "best_effort",
                "probe_module": "tcp",
            },
        },
    ]

    return entries

# Prometheus reload

def reload_prometheus():
    try:
        r = requests.post(f"{PROMETHEUS_URL}/api/v1/admin/tsdb/clean_tombstones", timeout=5)
        print(f"  Prometheus tombstone cleanup: {r.status_code}")
    except Exception as e:
        print(f"  Prometheus cleanup skipped: {e}")


# Target file writer with atomic rename + retry

def _write_targets(targets: list[dict]) -> None:
    tmp = TARGETS_FILE + ".tmp"
    for attempt in range(3):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                yaml.dump(targets, f, default_flow_style=False, allow_unicode=True)
            os.replace(tmp, TARGETS_FILE)
            print(f"  Wrote {len(targets)} target group(s) to {TARGETS_FILE}")
            return
        except OSError as e:
            print(f"  Write attempt {attempt + 1} failed: {e}")
            time.sleep(2)
    print("  ERROR: could not write targets file after 3 attempts")


# Main loop

def run_discovery():
    print("=== Network Discovery Service started ===")

    while True:
        print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Running discovery scan ...")

        # --- Detect host network ---
        if HOST_SUBNET:
            subnet = HOST_SUBNET
            host_ip = ""
            gateway_ip = str(ipaddress.IPv4Network(subnet).network_address + 1)
            print(f"  Using HOST_SUBNET override: {subnet}")
        else:
            try:
                host_ip = get_host_ip()
                subnet = derive_subnet(host_ip)
                gateway_ip = str(ipaddress.IPv4Network(subnet).network_address + 1)
                print(f"  Detected host IP: {host_ip}  →  subnet: {subnet}  →  gateway: {gateway_ip}")
            except Exception as e:
                print(f"  Could not detect host network: {e}. Retrying in 60s.")
                time.sleep(60)
                continue

        # --- Scan ---
        discovered = scan_subnet(subnet, exclude_ip=host_ip)
        print(f"  Found {len(discovered)} live device(s): "
              + ", ".join(f"{d['ip']}({d['probe']})" for d in discovered))

        # --- Write targets file ---
        targets = build_targets(discovered, gateway_ip)
        _write_targets(targets)

        reload_prometheus()

        print(f"  Next scan in {SCAN_INTERVAL}s")
        time.sleep(SCAN_INTERVAL)


if __name__ == "__main__":
    run_discovery()
