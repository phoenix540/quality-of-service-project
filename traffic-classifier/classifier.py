"""
Traffic classifier — combines HTTP banner, port scan, mDNS, and network
signal data (RTT + jitter + packet loss from Prometheus) to determine device
type and activity, then updates traffic_classes.json and policy.json so
compute_risk() reprioritises automatically.

Note on mDNS: Docker bridge networking on Windows does not forward multicast,
so the in-container Zeroconf scan finds nothing.  Run mdns_host_scan.py on
the host machine to populate mdns_cache.json; this file is read here and
merged with any in-container results.
"""

import json
import os
import socket
import time
import threading
import requests
from zeroconf import ServiceBrowser, Zeroconf
from fingerprints import (
    HTTP_BANNER_RULES,
    PORT_RULES,
    MDNS_RULES,
    DeviceProfile,
    classify_by_network_signal,
)

PROMETHEUS_URL       = os.getenv("PROMETHEUS_URL", "http://prometheus:9090")
TRAFFIC_CLASS_FILE   = os.getenv("TRAFFIC_CLASS_FILE", "/config/traffic_classes.json")
POLICY_FILE          = os.getenv("POLICY_FILE", "/config/policy.json")
MDNS_CACHE_FILE      = os.getenv("MDNS_CACHE_FILE", "/config/mdns_cache.json")
BANDWIDTH_CACHE_FILE = os.getenv("BANDWIDTH_CACHE_FILE", "/config/bandwidth_cache.json")
BANDWIDTH_MAX_AGE_S  = int(os.getenv("BANDWIDTH_MAX_AGE_S", "60"))   # treat cache as stale after N seconds
TCP_TIMEOUT          = float(os.getenv("TCP_TIMEOUT", "0.5"))
HTTP_TIMEOUT         = float(os.getenv("HTTP_TIMEOUT", "2.0"))
MDNS_LISTEN_SECONDS  = int(os.getenv("MDNS_LISTEN_SECONDS", "8"))

_FINGERPRINT_PORTS = sorted(PORT_RULES.keys())


# ---------------------------------------------------------------------------
# Signal 1 — HTTP banner grab
# ---------------------------------------------------------------------------

def _http_fingerprint(ip: str) -> DeviceProfile | None:
    for scheme in ("http", "https"):
        try:
            resp = requests.get(
                f"{scheme}://{ip}/",
                timeout=HTTP_TIMEOUT,
                verify=False,
                allow_redirects=True,
            )
            blob = (
                resp.headers.get("Server", "") + " " +
                resp.headers.get("X-Powered-By", "") + " " +
                resp.text[:2000]
            ).lower()
            for keyword, profile in HTTP_BANNER_RULES:
                if keyword.lower() in blob:
                    return profile
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Signal 2 — Open port fingerprinting
# ---------------------------------------------------------------------------

def _port_fingerprint(ip: str) -> DeviceProfile | None:
    for port in _FINGERPRINT_PORTS:
        try:
            with socket.create_connection((ip, port), timeout=TCP_TIMEOUT):
                return PORT_RULES[port]
        except OSError:
            pass
    return None


# ---------------------------------------------------------------------------
# Signal 3 — mDNS / Zeroconf listener
# ---------------------------------------------------------------------------

class _MdnsCollector:
    def __init__(self):
        self.found: dict[str, DeviceProfile] = {}
        self._lock = threading.Lock()

    def add_service(self, zeroconf: Zeroconf, service_type: str, name: str):
        try:
            info = zeroconf.get_service_info(service_type, name, timeout=2000)
            if not info:
                return
            profile = MDNS_RULES.get(service_type)
            if not profile:
                return
            for addr in info.parsed_addresses():
                with self._lock:
                    existing = self.found.get(addr)
                    if not existing or profile.priority_weight > existing.priority_weight:
                        self.found[addr] = profile
        except Exception:
            pass

    def remove_service(self, zeroconf, service_type, name):
        pass

    def update_service(self, zeroconf, service_type, name):
        self.add_service(zeroconf, service_type, name)


def _load_mdns_cache() -> dict[str, DeviceProfile]:
    """Read results written by mdns_host_scan.py running on the host."""
    try:
        with open(MDNS_CACHE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        cached: dict[str, DeviceProfile] = {}
        for ip, service_types in data.get("devices", {}).items():
            for svc_type in service_types:
                profile = MDNS_RULES.get(svc_type)
                if not profile:
                    continue
                existing = cached.get(ip)
                if not existing or profile.priority_weight > existing.priority_weight:
                    cached[ip] = profile
        if cached:
            scanned_at = data.get("scanned_at", "unknown")
            print(f"  [classifier] mDNS cache loaded ({len(cached)} device(s), scanned {scanned_at})")
        return cached
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"  [classifier] mDNS cache read error: {e}")
        return {}


def _mdns_scan() -> dict[str, DeviceProfile]:
    # Host-side cache (works on Docker/Windows where multicast is blocked)
    cache = _load_mdns_cache()

    # In-container scan (works on Linux with host networking; usually empty on Windows)
    collector = _MdnsCollector()
    zc = Zeroconf()
    browsers = [ServiceBrowser(zc, svc_type, collector) for svc_type in MDNS_RULES]  # noqa: F841
    time.sleep(MDNS_LISTEN_SECONDS)
    zc.close()

    # Merge: keep highest-weight profile per IP
    results = dict(collector.found)
    for ip, profile in cache.items():
        existing = results.get(ip)
        if not existing or profile.priority_weight > existing.priority_weight:
            results[ip] = profile

    return results


# ---------------------------------------------------------------------------
# Signal 4 — Network signals from Prometheus (RTT + jitter + packet loss)
# Replaces the bandwidth approach: real data that is always available.
# ---------------------------------------------------------------------------

def _query_prometheus(promql: str) -> list:
    try:
        r = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query",
            params={"query": promql},
            timeout=5,
        )
        data = r.json()
        if data["status"] == "success":
            return data["data"]["result"]
    except Exception:
        pass
    return []


def _network_signals_by_ip() -> dict[str, dict]:
    """
    Returns {ip: {"rtt_ms": float, "jitter_ms": float, "loss_pct": float}}
    using qos:rtt_ms, qos:jitter_ms, and qos:packet_loss from Prometheus.
    """

    def _extract(metric: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for r in _query_prometheus(metric):
            instance = r["metric"].get("instance", "")
            ip = instance.split(":")[0]
            try:
                val = float(r["value"][1])
                if val == val:  # exclude NaN
                    out[ip] = max(out.get(ip, 0.0), val)
            except (ValueError, IndexError):
                pass
        return out

    rtt     = _extract("qos:rtt_ms")
    jitter  = _extract("qos:jitter_ms")
    loss    = _extract("qos:packet_loss")

    all_ips = set(rtt) | set(jitter) | set(loss)
    return {
        ip: {
            "rtt_ms":    round(rtt.get(ip, 0.0), 2),
            "jitter_ms": round(jitter.get(ip, 0.0), 2),
            "loss_pct":  round(loss.get(ip, 0.0), 2),
        }
        for ip in all_ips
    }


# ---------------------------------------------------------------------------
# Bandwidth cache — written by bandwidth_monitor.py on the host
# ---------------------------------------------------------------------------

def _bandwidth_from_capture() -> dict[str, dict]:
    """
    Returns {ip: {"total_mbps", "upload_mbps", "download_mbps"}} or {}
    if the file is missing or stale (older than BANDWIDTH_MAX_AGE_S).
    """
    try:
        with open(BANDWIDTH_CACHE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        # Staleness check
        updated_at = data.get("updated_at")
        if updated_at:
            import calendar
            ts = time.strptime(updated_at, "%Y-%m-%dT%H:%M:%SZ")
            age = time.time() - calendar.timegm(ts)
            if age > BANDWIDTH_MAX_AGE_S:
                return {}
        return data.get("devices", {})
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"  [classifier] Bandwidth cache read error: {e}")
        return {}


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------

def _strip_port(instance: str) -> str:
    return instance.split(":")[0]


def classify_devices(known_instances: list[str]) -> dict[str, dict]:
    """
    Run all signals against every known instance IP.
    Returns {instance: {"device_type", "activity", "traffic_class",
                        "priority_weight", "rtt_ms", "jitter_ms", "loss_pct", "signals"}}
    """
    print("  [classifier] Starting mDNS scan ...")
    mdns_results = _mdns_scan()
    print(f"  [classifier] mDNS found {len(mdns_results)} device(s)")

    signal_map = _network_signals_by_ip()
    bw_map     = _bandwidth_from_capture()
    if bw_map:
        print(f"  [classifier] Bandwidth cache: {len(bw_map)} active device(s)")
    else:
        print("  [classifier] Bandwidth cache: not available — using RTT fallback")

    results: dict[str, dict] = {}
    seen_ips: set[str] = set()

    BASELINE_IPS = {"8.8.8.8", "1.1.1.1"}
    KNOWN_PHONES: set[str] = set()

    for instance in known_instances:
        ip = _strip_port(instance)

        if ip in BASELINE_IPS:
            results[instance] = {
                "ip": ip,
                "device_type": "Internet Baseline",
                "activity": "Online / Idle",
                "traffic_class": "best_effort",
                "priority_weight": 1.0,
                "rtt_ms": signal_map.get(ip, {}).get("rtt_ms", 0.0),
                "jitter_ms": 0.0,
                "loss_pct": 0.0,
                "signals": ["baseline:skipped"],
                "classified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            continue

        # Gateways and infrastructure: IPs ending in .1 or known infra IPs
        is_gateway = ip.endswith(".1") or ip in {"192.168.197.2"}
        if is_gateway:
            results[instance] = {
                "ip": ip,
                "device_type": "Gateway / Router",
                "activity": "Routing",
                "traffic_class": "critical_app",
                "priority_weight": 1.4,
                "rtt_ms": signal_map.get(ip, {}).get("rtt_ms", 0.0),
                "jitter_ms": signal_map.get(ip, {}).get("jitter_ms", 0.0),
                "loss_pct": 0.0,
                "signals": ["infra:gateway"],
                "classified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            continue

        if ip in seen_ips:
            if ip in results:
                results[instance] = dict(results[ip])
            continue
        seen_ips.add(ip)

        signals: list[str] = []
        profile: DeviceProfile | None = None
        is_phone = ip in KNOWN_PHONES

        # 1. mDNS (highest specificity)
        if ip in mdns_results:
            profile = mdns_results[ip]
            signals.append(f"mDNS:{profile.device_type}")

        # 2. HTTP banner (skip for phones and pinned)
        if not profile and not is_phone:
            p = _http_fingerprint(ip)
            if p:
                profile = p
                signals.append(f"HTTP:{p.device_type}")

        # 3. Port fingerprint (skip for phones)
        if not profile and not is_phone:
            p = _port_fingerprint(ip)
            if p:
                profile = p
                signals.append(f"port:{p.device_type}")

        # 4. Bandwidth from packet capture (real Mbps — best signal when available)
        bw = bw_map.get(ip, {})
        total_mbps = bw.get("total_mbps", 0.0)
        sig = signal_map.get(ip, {"rtt_ms": 0.0, "jitter_ms": 0.0, "loss_pct": 0.0})

        if bw_map:
            # Bandwidth monitor is running — use real data.
            # If this IP is absent from the cache it means traffic < MIN_MBPS → Idle.
            from fingerprints import classify_by_bandwidth
            bw_profile = classify_by_bandwidth(total_mbps)
            activity   = bw_profile.activity
            act_class  = bw_profile.traffic_class
            act_weight = bw_profile.priority_weight
            signals.append(f"bw:{total_mbps:.2f}Mbps")
        else:
            # Fallback: RTT + jitter + packet loss from Prometheus
            net_profile = classify_by_network_signal(
                sig["rtt_ms"], sig["jitter_ms"], sig["loss_pct"]
            )
            activity   = net_profile.activity
            act_class  = net_profile.traffic_class
            act_weight = net_profile.priority_weight
            signals.append(
                f"rtt:{sig['rtt_ms']:.1f}ms "
                f"jitter:{sig['jitter_ms']:.1f}ms "
                f"loss:{sig['loss_pct']:.1f}%"
            )

        if not profile:
            profile = DeviceProfile(
                device_type=activity,
                traffic_class=act_class,
                priority_weight=act_weight,
            )
        else:
            # Activity signal can upgrade priority on a known device
            if act_weight > profile.priority_weight:
                profile = DeviceProfile(
                    device_type=profile.device_type,
                    traffic_class=act_class,
                    priority_weight=act_weight,
                )

        entry = {
            "ip": ip,
            "device_type": profile.device_type,
            "activity": activity,
            "traffic_class": profile.traffic_class,
            "priority_weight": round(profile.priority_weight, 2),
            "total_mbps": total_mbps,
            "rtt_ms": sig["rtt_ms"],
            "jitter_ms": sig["jitter_ms"],
            "loss_pct": sig["loss_pct"],
            "signals": signals,
            "classified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        results[instance] = entry
        results[ip] = entry

    return {k: v for k, v in results.items() if k in known_instances}


# ---------------------------------------------------------------------------
# Config file updater
# ---------------------------------------------------------------------------

def _load_json(path: str, default: dict) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _save_json(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def update_configs(classifications: dict[str, dict]):
    tc = _load_json(TRAFFIC_CLASS_FILE, {
        "default_class": "best_effort",
        "classes": {},
        "instance_class_map": {},
    })
    policy = _load_json(POLICY_FILE, {
        "default_weight": 1.0,
        "critical_instances": [],
        "instance_weights": {},
        "thresholds": {},
    })

    for instance, info in classifications.items():
        tc.setdefault("instance_class_map", {})[instance] = info["traffic_class"]
        policy.setdefault("instance_weights", {})[instance] = info["priority_weight"]

        if info["priority_weight"] >= 1.5:
            critical = policy.setdefault("critical_instances", [])
            if instance not in critical:
                critical.append(instance)
        else:
            policy["critical_instances"] = [
                i for i in policy.get("critical_instances", [])
                if i != instance
            ]

    _save_json(TRAFFIC_CLASS_FILE, tc)
    _save_json(POLICY_FILE, policy)
    print(f"  [classifier] Updated {TRAFFIC_CLASS_FILE} and {POLICY_FILE}")
