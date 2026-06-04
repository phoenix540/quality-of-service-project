"""
Run this script on your Windows machine (NOT inside Docker) to discover
mDNS/Bonjour services on your local network.

Results are written to mdns_cache.json in the same directory.
The traffic-classifier container reads this file automatically.

Usage:
    pip install zeroconf
    python mdns_host_scan.py

Run it once manually, or schedule it (e.g. every 5 minutes with Task Scheduler).
"""

import json
import os
import threading
import time

from zeroconf import ServiceBrowser, Zeroconf

SCAN_SECONDS = 15
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "mdns_cache.json")

SERVICE_TYPES = [
    "_airplay._tcp.local.",
    "_raop._tcp.local.",
    "_googlecast._tcp.local.",
    "_spotify-connect._tcp.local.",
    "_daap._tcp.local.",
    "_smb._tcp.local.",
    "_afpovertcp._tcp.local.",
    "_ipp._tcp.local.",
    "_printer._tcp.local.",
    "_pdl-datastream._tcp.local.",
    "_nvstream._tcp.local.",
    "_steam._tcp.local.",
    "_xbox._tcp.local.",
    "_psn._tcp.local.",
    "_homekit._tcp.local.",
    "_hap._tcp.local.",
    "_matter._tcp.local.",
    "_http._tcp.local.",
    "_ssh._tcp.local.",
    "_device-info._tcp.local.",
]

found: dict[str, list[str]] = {}
lock = threading.Lock()


class _Collector:
    def add_service(self, zc: Zeroconf, service_type: str, name: str):
        try:
            info = zc.get_service_info(service_type, name, timeout=2000)
            if not info:
                return
            for addr in info.parsed_addresses():
                with lock:
                    services = found.setdefault(addr, [])
                    if service_type not in services:
                        services.append(service_type)
                        print(f"  {addr}  →  {service_type}  ({name})")
        except Exception:
            pass

    def remove_service(self, *_):
        pass

    def update_service(self, zc, svc_type, name):
        self.add_service(zc, svc_type, name)


if __name__ == "__main__":
    print(f"Scanning mDNS for {SCAN_SECONDS}s …")
    collector = _Collector()
    zc = Zeroconf()
    browsers = [ServiceBrowser(zc, t, collector) for t in SERVICE_TYPES]  # noqa: F841
    time.sleep(SCAN_SECONDS)
    zc.close()

    output = {
        "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "devices": found,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nFound {len(found)} device(s). Saved to {OUTPUT_FILE}")
    for ip, services in sorted(found.items()):
        print(f"  {ip}: {services}")
