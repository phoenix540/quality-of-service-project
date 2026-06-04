"""
sniffer.py
----------
Packet capture engine (Windows-compatible via Npcap).

Responsibilities:
  - Sniff live IP/TCP/UDP packets using scapy.
  - Group packets into 5-tuple FlowRecords.
  - Periodically flush flows that have been idle long enough.
  - Call the TrafficClassifier on each finished flow and print the result.

Windows notes
-------------
  - Requires Npcap  (https://npcap.com)  installed BEFORE scapy.
  - Run the script as Administrator (right-click → "Run as administrator")
    or from an elevated Command Prompt / PowerShell.
  - Interface names on Windows look like
      "\\Device\\NPF_{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}"
    Use --list-ifaces to discover them (see main.py).
"""

import collections
import threading
import time
from typing import Dict, List, Optional, Callable
from config import (
    CONF_HIGH,
    CONF_MEDIUM,
    FLOW_IDLE_TIMEOUT_SEC,
    FLUSH_INTERVAL_SEC,
    MIN_PACKETS_TO_CLASSIFY,
    TOP_N_PROBABILITIES,
)
from classifier import TrafficClassifier
from flow_tracker import FlowKey, FlowRecord, extract_features

# Optional — only imported if --pfsense-ip is passed
try:
    from pfsense_agent import PfSenseAgent
    AGENT_AVAILABLE = True
except ImportError:
    AGENT_AVAILABLE = False

# ══════════════════════════════════════════════════════════════════════════
#  Sniffer
# ══════════════════════════════════════════════════════════════════════════

class Sniffer:
    """
    Captures packets, maintains flow state, and classifies finished flows.

    Parameters
    ----------
    classifier    : TrafficClassifier instance (already loaded).
    device_ip     : Optional IP to filter on.  None = capture everything.
    idle_timeout  : Seconds of silence before a flow is classified.
    iface         : Interface name.  None = scapy picks the default.
    """

    def __init__(
        self,
        classifier:   TrafficClassifier,
        device_ip:    Optional[str] = None,
        idle_timeout: float = 5.0 , #FLOW_IDLE_TIMEOUT_SEC,
        iface:        Optional[str] = None,
        agent = None,
        callback: Optional[Callable] = None  # NEW: Callback for UI updates
    ) -> None:
        self.clf             = classifier
        self.device_ip       = device_ip
        self.idle_timeout_us = idle_timeout * 1_000_000
        self.iface           = iface
        self.agent           = agent
        self.on_classify = callback # this is new for the streamlit part

        # NEW: Thread-safe buffer for the last 100 flows
        self.flow_buffer = collections.deque(maxlen=100)

        self._flows: Dict[FlowKey, FlowRecord] = {}
        self._lock    = threading.Lock()
        self._stats   = collections.Counter()
        self._running = False
        self._stop_event = threading.Event()

    # ──────────────────────────────────────────────────────────────────────
    #  Packet handler  (called by scapy for every captured packet)
    # ──────────────────────────────────────────────────────────────────────

    def _on_packet(self, pkt) -> None:
        try:
            from scapy.layers.inet import IP, TCP, UDP
        except ImportError:
            from scapy.all import IP, TCP, UDP

        if not pkt.haslayer(IP):
            return

        ip  = pkt[IP]
        src = ip.src
        dst = ip.dst

        # Optional single-device filter
        if self.device_ip and src != self.device_ip and dst != self.device_ip:
            return

        # Extract ports (TCP or UDP only)
        if pkt.haslayer(TCP):
            sport, dport, proto = pkt[TCP].sport, pkt[TCP].dport, "TCP"
        elif pkt.haslayer(UDP):
            sport, dport, proto = pkt[UDP].sport, pkt[UDP].dport, "UDP"
        else:
            return

        # Canonical flow key: lower IP / port first so both directions
        # map to the same key.
        if (src, sport) <= (dst, dport):
            key: FlowKey = (src, dst, sport, dport, proto)
            is_forward = True
        else:
            key = (dst, src, dport, sport, proto)
            is_forward = False

        ts_us  = float(pkt.time) * 1_000_000
        nbytes = len(pkt)

        with self._lock:
            if key not in self._flows:
                self._flows[key] = FlowRecord(key=key)
            self._flows[key].add_packet(ts_us, nbytes, is_forward)

        self._stats["packets"] += 1

    # ──────────────────────────────────────────────────────────────────────
    #  Background flush thread
    # ──────────────────────────────────────────────────────────────────────

    def _flush_loop(self) -> None:
        """Runs in a daemon thread; flushes idle flows every FLUSH_INTERVAL_SEC."""
        while self._running:
            time.sleep(FLUSH_INTERVAL_SEC)
            self._flush_idle_flows()

    def _flush_idle_flows(self) -> None:
        now_us = time.time() * 1_000_000
        to_classify: List[FlowRecord] = []
        active_to_update: List[FlowRecord] = []

        with self._lock:
            expired_keys = [
                k for k, rec in self._flows.items()
                if now_us - rec.last_ts_us > self.idle_timeout_us
            ]
            for k in expired_keys:
                to_classify.append(self._flows.pop(k))
                
            for k, rec in self._flows.items():
                if k not in expired_keys and rec.n_packets >= MIN_PACKETS_TO_CLASSIFY:
                    active_to_update.append(rec)

        for rec in to_classify:
            self._classify_and_print(rec, is_final=True)
            
        for rec in active_to_update:
            self._classify_and_print(rec, is_final=False)

    def _flush_all_flows(self) -> None:
        """Flush every remaining open flow (called on shutdown)."""
        with self._lock:
            remaining = list(self._flows.values())
            self._flows.clear()
        for rec in remaining:
            self._classify_and_print(rec, is_final=True)

    # ──────────────────────────────────────────────────────────────────────
    #  Classification + display
    # ──────────────────────────────────────────────────────────────────────

    def _classify_and_print(self, rec: FlowRecord, is_final: bool = False) -> None:
        if rec.n_packets < 3 :  #MIN_PACKETS_TO_CLASSIFY:
            return

        # Avoid classifying active flows repeatedly if no new bytes arrived
        if not is_final and rec.n_bytes <= rec._last_growth_bytes:
            return

        growth_rate = rec.bytes_growth_rate
        rec._last_growth_bytes = rec.n_bytes
        rec._last_growth_ts = rec.last_ts_us

        features = extract_features(rec)
        result   = self.clf.predict(features, n_packets=rec.n_packets, history=rec.history)        
        # update recent history
        rec.history.append(result["predicted_class"])

        # Extract key components for logic and logging
        src_ip, dst_ip, sport, dport, proto = rec.key
        dur_ms = (rec.last_ts_us - rec.start_ts_us) / 1_000.0
        conf   = result["confidence"]

        # ── pfSense agent: prioritize VoIP flows ──────────────────────
        if self.agent is not None:
            if self.agent.should_prioritize(result["predicted_class"], result["confidence"]):
                self.agent.prioritize_flow(
                    src_ip   = src_ip,
                    src_port = sport,
                    dst_ip   = dst_ip,
                    dst_port = dport,
                    proto    = proto,
                )

        # 4. NEW: Prepare data for Streamlit Dashboard
        ui_data = {
            "timestamp": time.strftime('%H:%M:%S'),
            "status": "FINAL" if is_final else "ACTIVE",
            "connection": f"{src_ip}:{sport} → {dst_ip}:{dport}",
            "proto": proto,
            "prediction": result['predicted_class'],
            "confidence": result['confidence'],
            "growth": growth_rate / 1024.0, # KB/s
            "packets": rec.n_packets,
            "bytes": rec.n_bytes
        }

        # 5. UI EMITTER: Prepare data for the Streamlit Dashboard
        ui_payload = {
            "timestamp": time.strftime('%H:%M:%S'),
            "status": "FINAL" if is_final else "ACTIVE",
            "connection": f"{src_ip}:{sport} → {dst_ip}:{dport}",
            "proto": proto,
            "class": result["predicted_class"],
            "confidence": conf,
            "kbps": growth_rate / 1024.0,
            "duration_ms": dur_ms
        }

        with self._lock:
            self.flow_buffer.append(ui_data)
        
        if self.on_classify:
            try:
                self.on_classify(ui_data)
            except Exception:
                pass # Prevent UI callback failures from crashing the sniffer

        # Confidence colour flag
        if conf >= CONF_HIGH:
            flag = "🟢"
        elif conf >= CONF_MEDIUM:
            flag = "🟡"
        else:
            flag = "🔴"

        # Top-N probabilities
        top_probs = sorted(
            result["all_probabilities"].items(),
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        top_str = "  |  ".join(f"{cls}: {p*100:.1f}%" for cls, p in top_probs)

        status_label = "[FINAL]" if is_final else "[ACTIVE]"

        # Show whether agent acted on this flow
        agent_tag = ""
        if self.agent is not None and self.agent.should_prioritize(
            result["predicted_class"], result["confidence"]
        ):
            agent_tag = "  🔵 QoS injected"

        print(
            f"\n{flag} [{time.strftime('%H:%M:%S')}] {status_label} "
            f"{src_ip}:{sport}  →  {dst_ip}:{dport}  ({proto}){agent_tag}\n"
            f"   ┣ Prediction : {result['predicted_class']:<15s}  "
            f"confidence {conf*100:.1f}%\n"
            f"   ┣ Top-3           : {top_str}\n"
            f"   ┗ Flow info  : {rec.n_packets} pkts  │  "
            f"{rec.n_bytes:,} bytes  │  Growth: {growth_rate/1024:.1f} KB/s  │  {dur_ms:.1f} ms"
        )
        self._stats["classified"] += 1

    # ──────────────────────────────────────────────────────────────────────
    #  Public API
    # ──────────────────────────────────────────────────────────────────────

    def start(self) -> None:
        """
        Start sniffing.  Blocks until Ctrl+C.
        Must be called from an Administrator / elevated process on Windows.
        """
        try:
            from scapy.all import sniff as scapy_sniff
        except ImportError:
            raise RuntimeError(
                "scapy is not installed.  Run:  pip install scapy\n"
                "Also make sure Npcap is installed on Windows."
            )

        device_info = f"device {self.device_ip}" if self.device_ip else "all devices"
        iface_info  = self.iface if self.iface else "default interface"

        print(f"\n🚀  Sniffing on  [{iface_info}]")
        print(f"    Monitoring   : {device_info}")
        print(f"    Idle timeout : {self.idle_timeout_us / 1e6:.1f}s  │  "
              f"Flush interval : {FLUSH_INTERVAL_SEC}s")
        print("    Press Ctrl+C to stop.\n")
        print("─" * 70)

        self._running = True
        self._stop_event.clear()

        # Start background flush thread
        flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        flush_thread.start()

        try:
            scapy_sniff(
                iface=self.iface,
                prn=self._on_packet,
                store=False,
                filter="ip",
                stop_filter=lambda _: self._stop_event.is_set(),
            )
        except KeyboardInterrupt:
            print("\n\n Stopping — flushing remaining flows ...")
        except PermissionError as e:
            raise RuntimeError(
                f"Permission denied sniffing on {self.iface}. "
                "Run as Administrator and ensure Npcap is installed."
            ) from e
        except OSError as e:
            raise RuntimeError(
                f"Cannot open interface '{self.iface}': {e}. "
                "Check Npcap is installed and the interface name is correct."
            ) from e
        except Exception as e:
            raise RuntimeError(f"Sniff failed on '{self.iface}': {type(e).__name__}: {e}") from e
        finally:
            self._running = False
            self._flush_all_flows()
            self._print_summary()

    def stop(self) -> None:
        """Signal the sniff loop to stop on the next packet (or within ~1s)."""
        self._stop_event.set()

    def _print_summary(self) -> None:
        print(f"\n{'─'*70}")
        print(f"📊  Session summary")
        print(f"    Packets captured  : {self._stats['packets']:,}")
        print(f"    Flows classified  : {self._stats['classified']:,}")
        print(f"{'─'*70}\n")
