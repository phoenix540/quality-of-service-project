"""
flow_tracker.py
---------------
Responsible for two things:

1.  FlowRecord  — accumulates raw packet data (timestamps, sizes)
    for a single 5-tuple network flow.

2.  extract_features()  — converts a finalised FlowRecord into the
    23-column feature dict that the XGBoost model expects.
    The names and sentinel (-1) logic match the notebook exactly.
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import List, Tuple

from config import IDLE_THRESHOLD_US

# Type alias for a flow's unique key
FlowKey = Tuple[str, str, int, int, str]
# (src_ip, dst_ip, src_port, dst_port, protocol)


# ══════════════════════════════════════════════════════════════════════════
#  FlowRecord
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class FlowRecord:
    """
    Accumulates per-packet data for one 5-tuple flow.
    Call add_packet() for every captured packet that belongs to this flow.
    Call finalise() once before extracting features (closes the last burst).
    """

    key: FlowKey

    # Timestamps (µs since epoch)
    start_ts_us:  float = 0.0
    last_ts_us:   float = 0.0

    # Inter-arrival times (µs) per direction and combined
    fwd_iats_us:  List[float] = field(default_factory=list)
    bwd_iats_us:  List[float] = field(default_factory=list)
    flow_iats_us: List[float] = field(default_factory=list)

    # Packet / byte counters
    n_packets: int = 0
    n_bytes:   int = 0

    # Active-burst and idle-period tracking
    active_starts:   List[float] = field(default_factory=list)
    active_ends:     List[float] = field(default_factory=list)
    idle_durations:  List[float] = field(default_factory=list)

    # Internal burst state
    _burst_start: float = field(default=0.0, repr=False)
    _last_pkt_ts: float = field(default=0.0, repr=False)
    _finalised:   bool  = field(default=False, repr=False)

    # History & Cumulative Metrics
    history: List[str] = field(default_factory=list)
    _last_growth_bytes: int = field(default=0, repr=False)
    _last_growth_ts: float = field(default=0.0, repr=False)

    @property
    def bytes_growth_rate(self) -> float:
        """Tracks the 'growth rate' of bytes over time (bytes/sec since last snapshot)."""
        dur_sec = (self.last_ts_us - self._last_growth_ts) / 1_000_000.0
        if dur_sec <= 0:
            return 0.0
        return (self.n_bytes - self._last_growth_bytes) / dur_sec

    # ------------------------------------------------------------------
    def add_packet(self, ts_us: float, pkt_bytes: int, is_forward: bool) -> None:
        """Register one packet into this flow."""
        if self.n_packets == 0:
            # First packet: initialise timestamps and burst
            self.start_ts_us  = ts_us
            self._burst_start = ts_us
            self._last_pkt_ts = ts_us
        else:
            iat = ts_us - self.last_ts_us
            self.flow_iats_us.append(iat)

            if is_forward:
                self.fwd_iats_us.append(iat)
            else:
                self.bwd_iats_us.append(iat)

            # Active / idle burst logic ──────────────────────────────
            if iat >= IDLE_THRESHOLD_US:
                # Gap large enough → close the current active burst,
                # record the idle period, start a new burst.
                self.active_starts.append(self._burst_start)
                self.active_ends.append(self._last_pkt_ts)
                self.idle_durations.append(iat)
                self._burst_start = ts_us

        self.last_ts_us   = ts_us
        self._last_pkt_ts = ts_us
        self.n_packets   += 1
        self.n_bytes     += pkt_bytes

    # ------------------------------------------------------------------
    def finalise(self) -> None:
        """Close the final active burst. Safe to call more than once."""
        if not self._finalised and self.n_packets > 0:
            self.active_starts.append(self._burst_start)
            self.active_ends.append(self._last_pkt_ts)
            self._finalised = True


# ══════════════════════════════════════════════════════════════════════════
#  Helper
# ══════════════════════════════════════════════════════════════════════════

def _safe_stats(values: List[float]) -> Tuple[float, float, float, float]:
    """Return (min, max, mean, pstdev) or (0,0,0,0) for an empty list."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    mn = min(values)
    mx = max(values)
    mu = statistics.mean(values)
    sd = statistics.pstdev(values) if len(values) > 1 else 0.0
    return mn, mx, mu, sd


# ══════════════════════════════════════════════════════════════════════════
#  Feature extraction
# ══════════════════════════════════════════════════════════════════════════

def extract_features(rec: FlowRecord) -> dict:
    """
    Convert a FlowRecord into the 23-feature dict the model expects.
    Column names must match FEATURE_COLS from the notebook exactly.
    Sentinel value -1 is used for features that cannot be computed
    (e.g. no backward packets → backward IAT features = -1).
    """

    # ── Duration ──────────────────────────────────────────────────────────
    duration = (rec.last_ts_us - rec.start_ts_us) if rec.n_packets > 1 else 0.0

    # ── Forward IATs ──────────────────────────────────────────────────────
    fwd = rec.fwd_iats_us
    if fwd:
        total_fiat = len(fwd)
        min_fiat   = min(fwd)
        max_fiat   = max(fwd)
        mean_fiat  = statistics.mean(fwd)
    else:
        total_fiat = min_fiat = max_fiat = mean_fiat = -1   # sentinel

    # ── Backward IATs ─────────────────────────────────────────────────────
    bwd = rec.bwd_iats_us
    if bwd:
        total_biat = len(bwd)
        min_biat   = min(bwd)
        max_biat   = max(bwd)
        mean_biat  = statistics.mean(bwd)
    else:
        total_biat = min_biat = max_biat = mean_biat = -1   # sentinel

    # ── Flow-level IATs ───────────────────────────────────────────────────
    flow_iats = rec.flow_iats_us
    if flow_iats:
        min_flowiat, max_flowiat, mean_flowiat, std_flowiat = _safe_stats(flow_iats)
    else:
        min_flowiat = max_flowiat = -1                       # sentinel
        mean_flowiat = std_flowiat = 0.0

    # ── Throughput ────────────────────────────────────────────────────────
    dur_sec = duration / 1_000_000.0
    flowPktsPerSecond  = rec.n_packets / dur_sec if dur_sec > 0 else 0.0
    flowBytesPerSecond = rec.n_bytes   / dur_sec if dur_sec > 0 else 0.0

    # ── Active burst durations ────────────────────────────────────────────
    # Dynamically append ongoing burst to avoid modifying the FlowRecord
    active_starts_temp = rec.active_starts.copy()
    active_ends_temp = rec.active_ends.copy()
    
    if not rec._finalised and rec.n_packets > 0:
        active_starts_temp.append(rec._burst_start)
        active_ends_temp.append(rec._last_pkt_ts)

    active_durations = [
        e - s
        for s, e in zip(active_starts_temp, active_ends_temp)
    ]
    if active_durations:
        min_active, max_active, mean_active, std_active = _safe_stats(active_durations)
    else:
        min_active = max_active = -1                         # sentinel
        mean_active = std_active = 0.0

    # ── Idle durations ────────────────────────────────────────────────────
    if rec.idle_durations:
        min_idle, max_idle, mean_idle, std_idle = _safe_stats(rec.idle_durations)
    else:
        min_idle = max_idle = -1                             # sentinel
        mean_idle = std_idle = 0.0

    return {
        "duration"           : duration,
        "total_fiat"         : total_fiat,
        "total_biat"         : total_biat,
        "min_fiat"           : min_fiat,
        "min_biat"           : min_biat,
        "max_fiat"           : max_fiat,
        "max_biat"           : max_biat,
        "mean_fiat"          : mean_fiat,
        "mean_biat"          : mean_biat,
        "flowPktsPerSecond"  : flowPktsPerSecond,
        "flowBytesPerSecond" : flowBytesPerSecond,
        "min_flowiat"        : min_flowiat,
        "max_flowiat"        : max_flowiat,
        "mean_flowiat"       : mean_flowiat,
        "std_flowiat"        : std_flowiat,
        "min_active"         : min_active,
        "mean_active"        : mean_active,
        "max_active"         : max_active,
        "std_active"         : std_active,
        "min_idle"           : min_idle,
        "mean_idle"          : mean_idle,
        "max_idle"           : max_idle,
        "std_idle"           : std_idle,
    }
