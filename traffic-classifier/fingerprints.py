"""
Device and activity fingerprint database.

Three signal types are combined to classify each device:
  1. HTTP banner — Server header / page title from port 80
  2. Open ports   — known service signatures per device type
  3. mDNS services — Zeroconf service types advertised by the device
  4. Bandwidth pattern — derived from Prometheus metrics

Each match yields a (device_type, traffic_class, weight_hint) tuple.
The first matching rule wins; rules are ordered by specificity.
"""

from dataclasses import dataclass


@dataclass
class DeviceProfile:
    device_type: str       # human-readable label
    traffic_class: str     # must match a key in traffic_classes.json
    priority_weight: float # suggested instance_weight override in policy.json


# ---------------------------------------------------------------------------
# HTTP banner fingerprints
# key = substring to search (case-insensitive) in Server header or page body
# ---------------------------------------------------------------------------
HTTP_BANNER_RULES: list[tuple[str, DeviceProfile]] = [
    # Smart TVs
    ("samsung", DeviceProfile("Samsung Smart TV", "video", 1.5)),
    ("lg webos", DeviceProfile("LG Smart TV", "video", 1.5)),
    ("hisense", DeviceProfile("Hisense Smart TV", "video", 1.5)),
    ("philips", DeviceProfile("Philips Smart TV", "video", 1.5)),
    ("tclweb", DeviceProfile("TCL Smart TV", "video", 1.5)),
    # Streaming sticks / set-top boxes
    ("chromecast", DeviceProfile("Chromecast", "video", 1.5)),
    ("fire tv", DeviceProfile("Amazon Fire TV", "video", 1.5)),
    ("appletv", DeviceProfile("Apple TV", "video", 1.5)),
    ("roku", DeviceProfile("Roku", "video", 1.5)),
    # Gaming consoles
    ("playstation", DeviceProfile("PlayStation", "critical_app", 1.6)),
    ("xbox", DeviceProfile("Xbox", "critical_app", 1.6)),
    ("nintendo", DeviceProfile("Nintendo Switch", "critical_app", 1.5)),
    # Network equipment
    ("huawei", DeviceProfile("Huawei CPE/Router", "critical_app", 1.8)),
    ("zte", DeviceProfile("ZTE Router", "critical_app", 1.8)),
    ("tp-link", DeviceProfile("TP-Link Router/AP", "critical_app", 1.7)),
    ("dd-wrt", DeviceProfile("DD-WRT Router", "critical_app", 1.8)),
    ("openwrt", DeviceProfile("OpenWrt Router", "critical_app", 1.8)),
    ("mikrotik", DeviceProfile("MikroTik Router", "critical_app", 1.8)),
    ("ubiquiti", DeviceProfile("Ubiquiti AP", "critical_app", 1.7)),
    ("synology", DeviceProfile("Synology NAS", "critical_app", 1.4)),
    ("qnap", DeviceProfile("QNAP NAS", "critical_app", 1.4)),
    # Printers
    ("hewlett-packard", DeviceProfile("HP Printer", "bulk", 1.0)),
    ("canon", DeviceProfile("Canon Printer", "bulk", 1.0)),
    ("epson", DeviceProfile("Epson Printer", "bulk", 1.0)),
    # Cameras / IoT
    ("hikvision", DeviceProfile("Hikvision Camera", "best_effort", 1.1)),
    ("dahua", DeviceProfile("Dahua Camera", "best_effort", 1.1)),
    ("reolink", DeviceProfile("Reolink Camera", "best_effort", 1.1)),
    ("ring", DeviceProfile("Ring Doorbell", "best_effort", 1.1)),
    # VoIP
    ("asterisk", DeviceProfile("Asterisk PBX", "voip", 1.8)),
    ("grandstream", DeviceProfile("Grandstream VoIP", "voip", 1.8)),
    ("cisco spa", DeviceProfile("Cisco VoIP Phone", "voip", 1.9)),
    # Generic router/gateway login pages
    ("cuscss", DeviceProfile("Home Router", "critical_app", 1.8)),
    ("luci", DeviceProfile("OpenWrt Router", "critical_app", 1.8)),
    ("dsl-n", DeviceProfile("ASUS Router", "critical_app", 1.8)),
    ("routerlogin", DeviceProfile("Netgear Router", "critical_app", 1.8)),
    ("tenda", DeviceProfile("Tenda Router", "critical_app", 1.8)),
    ("login.html", DeviceProfile("Home Router", "critical_app", 1.7)),
    ("router", DeviceProfile("Home Router", "critical_app", 1.7)),
]


# ---------------------------------------------------------------------------
# Open port fingerprints
# key = port number, value = DeviceProfile if that port is open
# ---------------------------------------------------------------------------
PORT_RULES: dict[int, DeviceProfile] = {
    # Streaming / media
    8008: DeviceProfile("Chromecast / Cast device", "video", 1.5),
    8009: DeviceProfile("Chromecast / Cast device", "video", 1.5),
    8200: DeviceProfile("DLNA Media Server", "video", 1.4),
    1900: DeviceProfile("UPnP / Smart TV", "video", 1.4),
    # Gaming
    3074: DeviceProfile("Xbox", "critical_app", 1.6),
    9308: DeviceProfile("PlayStation Network", "critical_app", 1.6),
    6667: DeviceProfile("Gaming (IRC/chat)", "critical_app", 1.4),
    # VoIP
    5060: DeviceProfile("SIP VoIP", "voip", 1.9),
    5061: DeviceProfile("SIP/TLS VoIP", "voip", 1.9),
    4569: DeviceProfile("IAX2 VoIP (Asterisk)", "voip", 1.8),
    # NAS / file sharing
    5000: DeviceProfile("Synology DSM", "critical_app", 1.3),
    5001: DeviceProfile("Synology DSM HTTPS", "critical_app", 1.3),
    445:  DeviceProfile("Windows PC", "bulk", 1.1),
    548:  DeviceProfile("AFP / Apple File Share", "bulk", 1.1),
    # Network equipment
    179:  DeviceProfile("BGP Router", "critical_app", 1.9),
    161:  DeviceProfile("SNMP Device", "critical_app", 1.6),
    # Cameras
    554:  DeviceProfile("RTSP IP Camera", "best_effort", 1.1),
    # IoT / home automation
    1883: DeviceProfile("MQTT Broker (IoT hub)", "best_effort", 1.0),
    8883: DeviceProfile("MQTT/TLS (IoT hub)", "best_effort", 1.0),
    51826: DeviceProfile("HomeKit", "best_effort", 1.0),
}


# ---------------------------------------------------------------------------
# mDNS / Zeroconf service type fingerprints
# key = mDNS service type string (from Zeroconf ServiceBrowser)
# ---------------------------------------------------------------------------
MDNS_RULES: dict[str, DeviceProfile] = {
    "_airplay._tcp.local.":       DeviceProfile("Apple TV / AirPlay", "video", 1.5),
    "_raop._tcp.local.":          DeviceProfile("AirPlay Audio", "voip", 1.6),
    "_googlecast._tcp.local.":    DeviceProfile("Chromecast / Cast device", "video", 1.5),
    "_spotify-connect._tcp.local.": DeviceProfile("Spotify Connect Speaker", "video", 1.3),
    "_daap._tcp.local.":          DeviceProfile("iTunes / Music Server", "video", 1.2),
    "_smb._tcp.local.":           DeviceProfile("Windows/Samba File Share", "bulk", 1.0),
    "_afpovertcp._tcp.local.":    DeviceProfile("Apple File Share (Mac)", "bulk", 1.0),
    "_ipp._tcp.local.":           DeviceProfile("Network Printer (IPP)", "bulk", 1.0),
    "_printer._tcp.local.":       DeviceProfile("Network Printer", "bulk", 1.0),
    "_pdl-datastream._tcp.local.": DeviceProfile("Network Printer (PDL)", "bulk", 1.0),
    "_nvstream._tcp.local.":      DeviceProfile("NVIDIA GameStream", "critical_app", 1.6),
    "_steam._tcp.local.":         DeviceProfile("Steam Gaming", "critical_app", 1.5),
    "_xbox._tcp.local.":          DeviceProfile("Xbox", "critical_app", 1.6),
    "_psn._tcp.local.":           DeviceProfile("PlayStation", "critical_app", 1.6),
    "_homekit._tcp.local.":       DeviceProfile("HomeKit Hub", "best_effort", 1.0),
    "_hap._tcp.local.":           DeviceProfile("HomeKit Accessory", "best_effort", 1.0),
    "_matter._tcp.local.":        DeviceProfile("Matter IoT", "best_effort", 1.0),
    "_http._tcp.local.":          DeviceProfile("Generic HTTP Device", "best_effort", 1.0),
    "_ssh._tcp.local.":           DeviceProfile("Linux/Mac SSH Server", "best_effort", 1.0),
    "_device-info._tcp.local.":   DeviceProfile("Apple Device", "best_effort", 1.0),
}


# ---------------------------------------------------------------------------
# Bandwidth pattern classification
# Ranges are in Mbps (megabits per second)
# ---------------------------------------------------------------------------
@dataclass
class BandwidthProfile:
    activity: str
    traffic_class: str
    priority_weight: float


BANDWIDTH_RULES: list[tuple[float, float, BandwidthProfile]] = [
    # (min_mbps, max_mbps, profile)
    (20.0, 9999, BandwidthProfile("4K Streaming",   "video",        1.7)),
    (5.0,  20.0, BandwidthProfile("HD Streaming",   "video",        1.5)),
    (1.0,  5.0,  BandwidthProfile("SD Streaming / Gaming", "critical_app", 1.4)),
    (0.1,  1.0,  BandwidthProfile("Active",         "best_effort",  1.2)),
    (0.02, 0.1,  BandwidthProfile("Light Browsing", "best_effort",  1.1)),
    (0.0,  0.02, BandwidthProfile("Idle",           "best_effort",  1.0)),
]


def classify_by_bandwidth(mbps: float) -> BandwidthProfile:
    for min_m, max_m, profile in BANDWIDTH_RULES:
        if min_m <= mbps < max_m:
            return profile
    return BandwidthProfile("Idle", "best_effort", 1.0)


# ---------------------------------------------------------------------------
# Network signal classification — RTT + jitter + packet loss from Prometheus
# Used instead of bandwidth when no SNMP/NetFlow is available.
# Thresholds tuned for local LAN (1-20 ms baseline).
# ---------------------------------------------------------------------------
@dataclass
class NetworkSignalProfile:
    activity: str
    traffic_class: str
    priority_weight: float


def classify_by_network_signal(
    rtt_ms: float,
    jitter_ms: float,
    loss_pct: float,
) -> NetworkSignalProfile:
    if loss_pct > 5.0:
        return NetworkSignalProfile("Network Issues", "best_effort", 0.9)
    # High jitter on LAN is a strong indicator of active streaming / large transfers
    if jitter_ms > 25.0:
        return NetworkSignalProfile("Heavy Traffic", "video", 1.7)
    if jitter_ms > 10.0 or rtt_ms > 120.0:
        return NetworkSignalProfile("Active", "best_effort", 1.4)
    if jitter_ms > 3.0 or rtt_ms > 50.0:
        return NetworkSignalProfile("Light Browsing", "best_effort", 1.1)
    if rtt_ms > 0.0:
        return NetworkSignalProfile("Online / Idle", "best_effort", 1.0)
    return NetworkSignalProfile("No Signal", "best_effort", 1.0)
