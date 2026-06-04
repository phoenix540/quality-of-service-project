"""
Passive per-IP bandwidth monitor using packet capture.

Run on the HOST machine (not in Docker).

Requirements:
    1. Install npcap: https://npcap.com  (free, tick "WinPcap API-compatible mode")
    2. pip install scapy

Usage:
    python bandwidth_monitor.py

Captures every IP packet on your WiFi interface, buckets bytes per IP in
10-second windows, and writes bandwidth_cache.json alongside this script.
The traffic-classifier container reads that file automatically.
"""

import json
import os
import threading
import time

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
WINDOW_SECONDS  = 10                    # recalculate bandwidth every N seconds
MIN_MBPS        = 0.005                 # ignore noise below this threshold
OUTPUT_FILE     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bandwidth_cache.json")

_VIRTUAL_KEYWORDS = ("vmware", "virtualbox", "vbox", "hyper-v", "vethernet",
                     "loopback", "bluetooth", "tap", "tunnel", "vmnet", "pseudo")

def _is_virtual(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in _VIRTUAL_KEYWORDS)

def _detect_subnet_prefix() -> str:
    """Auto-detect the local Wi-Fi subnet prefix, skipping virtual adapters."""
    import socket
    bad_prefixes = ("172.", "10.0.2.", "127.", "169.254.")
    try:
        from scapy.arch.windows import get_windows_if_list
        # Priority 1: adapter whose name contains wi-fi or wireless
        for iface in get_windows_if_list():
            name = iface.get("name", "") + iface.get("description", "")
            if _is_virtual(name):
                continue
            if not any(k in name.lower() for k in ("wi-fi", "wifi", "wireless", "wlan")):
                continue
            for ip in iface.get("ips", []):
                if not any(ip.startswith(e) for e in bad_prefixes) and ip.count(".") == 3:
                    return ip.rsplit(".", 1)[0] + "."
        # Priority 2: any non-virtual physical adapter
        for iface in get_windows_if_list():
            name = iface.get("name", "") + iface.get("description", "")
            if _is_virtual(name):
                continue
            for ip in iface.get("ips", []):
                if not any(ip.startswith(e) for e in bad_prefixes) and ip.count(".") == 3:
                    return ip.rsplit(".", 1)[0] + "."
    except Exception:
        pass
    return "192.168.1."

def _find_iface() -> str | None:
    try:
        from scapy.arch.windows import get_windows_if_list
        # Priority 1: Wi-Fi adapter matching our subnet prefix, non-virtual
        for iface in get_windows_if_list():
            name = iface.get("name", "") + iface.get("description", "")
            if _is_virtual(name):
                continue
            for ip in iface.get("ips", []):
                if ip.startswith(SUBNET_PREFIX):
                    return iface["name"]
    except Exception:
        pass
    return None

SUBNET_PREFIX = _detect_subnet_prefix()

# ---------------------------------------------------------------------------
# Packet counters (reset every window)
# ---------------------------------------------------------------------------
_bytes_up:   dict[str, int] = {}   # src IP  → bytes sent out
_bytes_down: dict[str, int] = {}   # dst IP  → bytes received
_lock = threading.Lock()


def _handle(pkt):
    try:
        from scapy.layers.inet import IP as _IP
        if _IP not in pkt:
            return
        size = len(pkt)
        src  = pkt[_IP].src
        dst  = pkt[_IP].dst
        with _lock:
            if src.startswith(SUBNET_PREFIX):
                _bytes_up[src] = _bytes_up.get(src, 0) + size
            if dst.startswith(SUBNET_PREFIX):
                _bytes_down[dst] = _bytes_down.get(dst, 0) + size
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Writer thread — flushes every WINDOW_SECONDS
# ---------------------------------------------------------------------------

def _writer():
    global _bytes_up, _bytes_down
    while True:
        time.sleep(WINDOW_SECONDS)
        with _lock:
            up_snap   = dict(_bytes_up);   _bytes_up   = {}
            down_snap = dict(_bytes_down); _bytes_down = {}

        devices: dict[str, dict] = {}
        for ip in set(up_snap) | set(down_snap):
            up_b   = up_snap.get(ip, 0)
            down_b = down_snap.get(ip, 0)
            total_b = up_b + down_b
            total_mbps = (total_b * 8) / (WINDOW_SECONDS * 1_000_000)
            if total_mbps < MIN_MBPS:
                continue
            devices[ip] = {
                "total_mbps":    round(total_mbps, 3),
                "upload_mbps":   round((up_b   * 8) / (WINDOW_SECONDS * 1_000_000), 3),
                "download_mbps": round((down_b * 8) / (WINDOW_SECONDS * 1_000_000), 3),
            }

        payload = {
            "updated_at":     time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "window_seconds": WINDOW_SECONDS,
            "devices":        devices,
        }
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        ts = payload["updated_at"]
        if devices:
            print(f"[{ts}] {len(devices)} active device(s):")
            for ip, bw in sorted(devices.items(), key=lambda x: -x[1]["total_mbps"]):
                print(f"  {ip:18s}  total={bw['total_mbps']:.2f}  "
                      f"up={bw['upload_mbps']:.2f}  down={bw['download_mbps']:.2f}  Mbps")
        else:
            print(f"[{ts}] No significant traffic detected")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from scapy.all import sniff

    iface = _find_iface()
    if not iface:
        print(f"ERROR: Could not find an interface on the {SUBNET_PREFIX}x subnet.\n")
        print("Available interfaces:")
        try:
            from scapy.arch.windows import get_windows_if_list
            for i in get_windows_if_list():
                print(f"  {i.get('name')}: {i.get('ips', [])}")
        except Exception as e:
            print(f"  (could not list: {e})")
        raise SystemExit(1)

    print(f"Interface : {iface}")
    print(f"Subnet    : {SUBNET_PREFIX}0/24  (auto-detected)")
    print(f"Window    : {WINDOW_SECONDS}s")
    print(f"Output    : {OUTPUT_FILE}")
    print("\nCapturing — press Ctrl+C to stop.\n")

    threading.Thread(target=_writer, daemon=True).start()
    sniff(iface=iface, filter="ip", prn=_handle, store=False)
