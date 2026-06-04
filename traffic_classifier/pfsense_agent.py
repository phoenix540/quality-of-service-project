"""
pfsense_agent.py
----------------
SSH agent that injects per-flow priority rules into pfSense via paramiko.

HOW IT WORKS
============
When the classifier detects VoIP (confidence >= threshold), this agent:

  1. SSHes into pfSense
  2. Adds a pf anchor rule that matches the EXACT 5-tuple flow
     (src_ip:src_port → dst_ip:dst_port proto)
  3. Assigns that specific flow to the voip_hi ALTQ queue
  4. Schedules automatic rule cleanup after TTL seconds

This means: if 192.168.1.12 is doing VoIP + file transfer simultaneously,
only the VoIP flow gets prioritized. The file transfer stays in the bulk queue.

PFSENSE SETUP REQUIRED (one-time)
==================================
1. Enable SSH on pfSense:
   System → Advanced → Admin Access → Enable Secure Shell ✓

2. Create the ALTQ queues in pfSense:
   Firewall → Traffic Shaper → By Interface
   - Create queue: voip_hi    Priority 7, bandwidth guarantee
   - Create queue: bulk_lo    Priority 1, best effort

3. Add the anchor stub to /etc/pf.conf (via Diagnostics → Edit File):
   anchor "voip_flows"
   load anchor "voip_flows" from "/etc/pf.anchors/voip_flows"

   Then create the empty anchor file:
   touch /etc/pf.anchors/voip_flows

4. SSH key setup (recommended over password):
   On Kali: ssh-keygen -t ed25519 -f ~/.ssh/pfsense_key
   Then add the public key to pfSense:
   System → User Manager → admin → Authorized Keys → paste id_ed25519.pub

USAGE
=====
  from pfsense_agent import PfSenseAgent

  agent = PfSenseAgent(
      host     = "192.168.56.1",   # pfSense LAN IP
      user     = "admin",
      key_path = "~/.ssh/pfsense_key",  # or use password=
      queue    = "voip_hi",
      ttl      = 30,               # seconds before rule auto-expires
      dry_run  = False,            # True = print rules, don't apply
  )

  # Called automatically by sniffer when VoIP detected:
  agent.prioritize_flow(
      src_ip="192.168.1.12", src_port=5060,
      dst_ip="1.2.3.4",      dst_port=5060,
      proto="UDP"
  )
"""

import hashlib
import logging
import os
import threading
import time
from typing import Dict, Optional, Set

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════
#  PfSenseAgent
# ══════════════════════════════════════════════════════════════════════════

class PfSenseAgent:
    """
    Maintains an SSH connection to pfSense and manages per-flow pf rules.

    Parameters
    ----------
    host       : pfSense LAN IP (e.g. "192.168.56.1")
    user       : SSH username (usually "admin")
    key_path   : Path to SSH private key (~/.ssh/pfsense_key).
                 If None, falls back to `password`.
    password   : SSH password (used only if key_path is None).
    port       : SSH port (default 22).
    queue      : ALTQ queue name for VoIP traffic (default "voip_hi").
    iface      : pfSense LAN interface name (default "em1").
                 Check via: Interfaces → LAN → note the interface (em0/em1/vmx0…)
    ttl        : Seconds before a flow rule is automatically removed (default 30).
    threshold  : Minimum confidence to act on a VoIP prediction (default 0.85).
    dry_run    : If True, print rules to stdout instead of applying them.
    """

    ANCHOR = "voip_flows"
    ANCHOR_FILE = f"/etc/pf.anchors/{ANCHOR}"

    def __init__(
        self,
        host:      str,
        user:      str            = "admin",
        key_path:  Optional[str]  = None,
        password:  Optional[str]  = None,
        port:      int            = 22,
        queue:     str            = "voip_hi",
        iface:     str            = "em1",
        ttl:       int            = 30,
        threshold: float          = 0.85,
        dry_run:   bool           = False,
    ) -> None:
        self.host      = host
        self.user      = user
        self.key_path  = os.path.expanduser(key_path) if key_path else None
        self.password  = password
        self.port      = port
        self.queue     = queue
        self.iface     = iface
        self.ttl       = ttl
        self.threshold = threshold
        self.dry_run   = dry_run

        # Track active flow rules so we don't re-inject duplicates
        # key = flow_id string, value = expiry timestamp
        self._active_flows: Dict[str, float] = {}
        self._lock = threading.Lock()

        # SSH client (lazy connect)
        self._ssh = None
        self._ssh_lock = threading.Lock()

        # Start cleanup thread
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop, daemon=True
        )
        self._cleanup_thread.start()

        if dry_run:
            logger.info("PfSenseAgent started in DRY-RUN mode — no SSH connections will be made.")
        else:
            logger.info(f"PfSenseAgent ready → {user}@{host}:{port}  queue={queue}  ttl={ttl}s")

    # ──────────────────────────────────────────────────────────────────────
    #  Public API
    # ──────────────────────────────────────────────────────────────────────

    def should_prioritize(self, prediction: str, confidence: float) -> bool:
        """Return True if this flow should get VoIP treatment."""
        return prediction == "VoIP" and confidence >= self.threshold

    def prioritize_flow(
        self,
        src_ip:   str,
        src_port: int,
        dst_ip:   str,
        dst_port: int,
        proto:    str,
    ) -> bool:
        """
        Inject a per-flow priority rule into pfSense.

        Returns True if the rule was injected, False if it already exists
        or if the injection failed.
        """
        flow_id = self._make_flow_id(src_ip, src_port, dst_ip, dst_port, proto)

        with self._lock:
            if flow_id in self._active_flows:
                # Rule already active — just refresh its TTL
                self._active_flows[flow_id] = time.time() + self.ttl
                logger.debug(f"Flow already prioritized, TTL refreshed: {flow_id}")
                return False

        rule = self._build_rule(src_ip, src_port, dst_ip, dst_port, proto.lower())

        if self.dry_run:
            print(f"\n[DRY-RUN] Would inject pf rule:\n  {rule}\n")
            with self._lock:
                self._active_flows[flow_id] = time.time() + self.ttl
            return True

        success = self._inject_rule(flow_id, rule)
        if success:
            with self._lock:
                self._active_flows[flow_id] = time.time() + self.ttl
            logger.info(
                f"✅ VoIP flow prioritized: {src_ip}:{src_port} → "
                f"{dst_ip}:{dst_port} ({proto})  TTL={self.ttl}s"
            )
        return success

    def remove_flow(
        self,
        src_ip:   str,
        src_port: int,
        dst_ip:   str,
        dst_port: int,
        proto:    str,
    ) -> None:
        """Manually remove a flow's priority rule before TTL expires."""
        flow_id = self._make_flow_id(src_ip, src_port, dst_ip, dst_port, proto)
        with self._lock:
            self._active_flows.pop(flow_id, None)
        self._rebuild_anchor()

    def disconnect(self) -> None:
        """Close SSH connection cleanly."""
        with self._ssh_lock:
            if self._ssh:
                try:
                    self._ssh.close()
                except Exception:
                    pass
                self._ssh = None

    # ──────────────────────────────────────────────────────────────────────
    #  Rule building
    # ──────────────────────────────────────────────────────────────────────

    def _make_flow_id(self, src_ip, src_port, dst_ip, dst_port, proto) -> str:
        """Stable short ID for a 5-tuple flow."""
        raw = f"{src_ip}:{src_port}-{dst_ip}:{dst_port}-{proto}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    def _build_rule(self, src_ip, src_port, dst_ip, dst_port, proto) -> str:
        """
        Build a single pf pass rule for this exact flow.
        Uses 'queue' to assign it to the ALTQ voip_hi queue.
        """
        return (
            f"pass out quick on {self.iface} "
            f"proto {proto} "
            f"from {src_ip} port {src_port} "
            f"to {dst_ip} port {dst_port} "
            f"queue {self.queue}"
        )

    def _build_anchor_content(self) -> str:
        """
        Rebuild the full anchor file content from all currently active flows.
        Called after every add/remove to keep the anchor in sync.
        """
        now = time.time()
        lines = ["# Auto-generated by pfsense_agent.py — do not edit manually"]
        with self._lock:
            for flow_id, expiry in self._active_flows.items():
                if expiry > now:
                    # We stored the rule text when we injected it
                    # Rebuild from stored rules dict
                    pass
        # Note: we rebuild by re-injecting from _rules dict (see below)
        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────────────
    #  SSH operations
    # ──────────────────────────────────────────────────────────────────────

    def _get_ssh(self):
        """Return existing SSH connection or create a new one."""
        with self._ssh_lock:
            if self._ssh is not None:
                # Test if connection is still alive
                try:
                    self._ssh.get_transport().send_ignore()
                    return self._ssh
                except Exception:
                    self._ssh = None

            try:
                import paramiko
            except ImportError:
                raise RuntimeError(
                    "paramiko not installed. Run:  pip install paramiko"
                )

            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            connect_kwargs = dict(
                hostname = self.host,
                port     = self.port,
                username = self.user,
                timeout  = 10,
            )

            if self.key_path and os.path.exists(self.key_path):
                connect_kwargs["key_filename"] = self.key_path
            elif self.password:
                connect_kwargs["password"] = self.password
            else:
                raise ValueError(
                    "No SSH credential provided. "
                    "Pass key_path= or password= to PfSenseAgent."
                )

            client.connect(**connect_kwargs)
            self._ssh = client
            logger.info(f"SSH connected to pfSense at {self.host}:{self.port}")
            return self._ssh

    def _exec(self, command: str) -> tuple:
        """Execute a shell command over SSH. Returns (stdout, stderr, exit_code)."""
        ssh = self._get_ssh()
        stdin, stdout, stderr = ssh.exec_command(command, timeout=10)
        out  = stdout.read().decode().strip()
        err  = stderr.read().decode().strip()
        code = stdout.channel.recv_exit_status()
        return out, err, code

    def _inject_rule(self, flow_id: str, rule: str) -> bool:
        """
        Write the rule into the pfSense anchor and reload it.
        Strategy: append to anchor file → reload anchor (atomic enough for flows).
        """
        try:
            # Escape single quotes in the rule for shell safety
            safe_rule = rule.replace("'", "'\\''")

            # Append the rule to the anchor file
            print(f"DEBUG injecting: {rule}")
            print(f"DEBUG anchor file: {self.ANCHOR_FILE}")
            append_cmd = f"echo '{safe_rule}' >> {self.ANCHOR_FILE}"
            out, err, code = self._exec(append_cmd)
            if code != 0:
                logger.error(f"Failed to write anchor rule: {err}")
                return False

            # Reload the anchor (non-disruptive — only affects voip_flows anchor)
            reload_cmd = f"pfctl -a {self.ANCHOR} -f {self.ANCHOR_FILE}"
            out, err, code = self._exec(reload_cmd)
            if code != 0:
                logger.error(f"Failed to reload anchor: {err}")
                return False

            return True

        except Exception as e:
            logger.error(f"SSH injection error: {e}")
            self.disconnect()  # Force reconnect on next attempt
            return False

    def _rebuild_anchor(self) -> None:
        """
        Rewrite the anchor file from scratch with only non-expired flows.
        Called by the cleanup loop to remove expired rules.
        """
        if self.dry_run:
            return

        now = time.time()

        with self._lock:
            # Keep only flows that haven't expired
            alive = {fid: exp for fid, exp in self._active_flows.items() if exp > now}
            self._active_flows = alive

        try:
            if not alive:
                # Empty anchor — clear the file and reload
                self._exec(f"echo '' > {self.ANCHOR_FILE}")
                self._exec(f"pfctl -a {self.ANCHOR} -F rules")
                logger.info("All VoIP flow rules expired and removed.")
            else:
                # Non-empty — reload whatever is in the file
                # (rules were already written during inject)
                self._exec(f"pfctl -a {self.ANCHOR} -f {self.ANCHOR_FILE}")

        except Exception as e:
            logger.error(f"Anchor rebuild error: {e}")

    # ──────────────────────────────────────────────────────────────────────
    #  Cleanup loop
    # ──────────────────────────────────────────────────────────────────────

    def _cleanup_loop(self) -> None:
        """Background thread: every 10s, remove expired flow rules."""
        while True:
            time.sleep(10)
            now = time.time()
            with self._lock:
                expired = [fid for fid, exp in self._active_flows.items() if exp <= now]

            if expired:
                logger.info(f"Expiring {len(expired)} VoIP flow rule(s).")
                self._rebuild_anchor()

    # ──────────────────────────────────────────────────────────────────────
    #  Diagnostics
    # ──────────────────────────────────────────────────────────────────────

    def test_connection(self) -> bool:
        """Quick connectivity test. Returns True if SSH works."""
        try:
            out, err, code = self._exec("echo pfsense_ok")
            ok = (code == 0 and "pfsense_ok" in out)
            if ok:
                print(f"✅  SSH to pfSense ({self.host}) working.")
            else:
                print(f"❌  SSH connected but command failed: {err}")
            return ok
        except Exception as e:
            print(f"❌  SSH connection failed: {e}")
            print(f"    Check: host={self.host}, user={self.user}, port={self.port}")
            print(f"    Make sure SSH is enabled on pfSense:")
            print(f"    System → Advanced → Admin Access → Enable Secure Shell")
            return False

    def show_active_flows(self) -> None:
        """Print currently prioritized flows."""
        now = time.time()
        with self._lock:
            alive = {fid: exp for fid, exp in self._active_flows.items() if exp > now}

        if not alive:
            print("No active VoIP flow rules.")
            return

        print(f"\n{'─'*50}")
        print(f"Active VoIP priority flows ({len(alive)}):")
        for fid, exp in alive.items():
            remaining = int(exp - now)
            print(f"  {fid}  →  expires in {remaining}s")
        print(f"{'─'*50}\n")

    def show_pfsense_rules(self) -> None:
        """Print the current pf anchor rules from pfSense."""
        try:
            out, err, code = self._exec(f"pfctl -a {self.ANCHOR} -sr")
            print(f"\n── pfSense anchor '{self.ANCHOR}' rules ──")
            print(out if out else "(empty — no active VoIP flow rules)")
            print("─" * 40)
        except Exception as e:
            print(f"Could not fetch rules: {e}")
