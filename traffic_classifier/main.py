"""
main.py
-------
Entry point for the real-time network traffic classifier.

REQUIREMENTS
============
1.  Install Npcap  (Windows packet capture driver)
    → https://npcap.com/#download
    → Install with "WinPcap API-compatible mode" checked.

2.  Install Python dependencies
    pip install scapy joblib xgboost scikit-learn numpy

3.  Copy the 5 model files produced by notebook Cell 16 into this folder:
        xgb_model.pkl
        scaler.pkl
        label_encoder.pkl
        feature_columns.pkl
        sentinel_cols.pkl

4.  Run as Administrator
    Right-click PowerShell / Command Prompt → "Run as administrator"
    then:
        python main.py

USAGE
=====
    # List available network interfaces (find your interface name first)
    python main.py --list-ifaces

    # Classify all traffic on the default interface
    python main.py

    # Classify traffic from/to one specific device (e.g. your phone)
    python main.py --device 192.168.1.42

    # Specify the interface explicitly (use name from --list-ifaces)
    python main.py --iface "Wi-Fi" --device 192.168.1.42

    # Shorter idle timeout = faster output (less accurate for slow flows)
    python main.py --idle-timeout 3

    # Point to a different folder for model .pkl files
    python main.py --model-dir C:\\Users\\you\\models
"""

import argparse
import sys

from config import FLOW_IDLE_TIMEOUT_SEC, MODEL_DIR


# ══════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════

def list_interfaces() -> None:
    """Print all network interfaces scapy can see on this machine."""
    try:
        from scapy.all import get_if_list, conf
    except ImportError:
        sys.exit("❌  scapy is not installed.  Run:  pip install scapy")

    print("\n📡  Available network interfaces:")
    print("─" * 60)

    try:
        # Windows: scapy can provide friendly names via ifaces dict
        from scapy.arch.windows import get_windows_if_list
        ifaces = get_windows_if_list()
        for iface in ifaces:
            name        = iface.get("name", "")
            description = iface.get("description", "")
            ips         = iface.get("ips", [])
            ip_str      = ", ".join(ips) if ips else "no IP"
            print(f"  Name        : {name}")
            print(f"  Description : {description}")
            print(f"  IPs         : {ip_str}")
            print()
    except Exception:
        # Fallback for non-Windows or import issues
        for iface in get_if_list():
            print(f"  {iface}")

    print("─" * 60)
    print("Use the 'Name' value with --iface\n")


def print_banner() -> None:
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║      Network Traffic Classifier  —  Real-Time Edition       ║")
    print("║   Model: XGBoost  │  Dataset: ISCX  │  7 Traffic Classes    ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    print("  Classes: Browsing │ Chat │ Email │ FileTransfer │")
    print("           P2P │ Streaming │ VoIP")
    print()
    print("  Confidence legend:  🟢 ≥85%   🟡 60–85%   🔴 <60%")
    print()


# ══════════════════════════════════════════════════════════════════════════
#  CLI argument parser
# ══════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Real-time network traffic classifier (XGBoost / ISCX features)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --list-ifaces
  python main.py --device 192.168.1.42
  python main.py --iface "Wi-Fi" --device 192.168.1.42 --idle-timeout 3
        """,
    )

    parser.add_argument(
        "--list-ifaces",
        action="store_true",
        help="Print available network interfaces and exit.",
    )
    parser.add_argument(
        "--iface",
        default=None,
        metavar="NAME",
        help=(
            'Network interface to sniff on (e.g. "Wi-Fi", "Ethernet"). '
            "Run --list-ifaces to find the correct name. "
            "Default: scapy picks automatically."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        metavar="IP",
        help=(
            "Only classify traffic from/to this IP address. "
            "Example: --device 192.168.1.42"
        ),
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=FLOW_IDLE_TIMEOUT_SEC,
        metavar="SECONDS",
        help=(
            f"Seconds of inactivity before a flow is classified. "
            f"Lower = faster output, higher = more complete flows. "
            f"Default: {FLOW_IDLE_TIMEOUT_SEC}"
        ),
    )
    parser.add_argument(
        "--model-dir",
        default=MODEL_DIR,
        metavar="PATH",
        help=(
            "Folder containing the 5 .pkl model files. "
            f"Default: '{MODEL_DIR}' (same folder as main.py)."
        ),
    )

    # ── pfSense agent arguments ───────────────────────────────────────────
    parser.add_argument(
        "--pfsense-ip",
        default=None,
        metavar="IP",
        help=(
            "pfSense LAN IP to SSH into for VoIP QoS injection. "
            "Example: --pfsense-ip 192.168.56.1  "
            "If omitted, the pfSense agent is disabled."
        ),
    )
    parser.add_argument(
        "--pfsense-user",
        default="admin",
        metavar="USER",
        help="pfSense SSH username. Default: admin",
    )
    parser.add_argument(
        "--pfsense-key",
        default=None,
        metavar="PATH",
        help=(
            "Path to SSH private key for pfSense. "
            "Example: --pfsense-key ~/.ssh/pfsense_key"
        ),
    )
    parser.add_argument(
        "--pfsense-password",
        default=None,
        metavar="PASS",
        help="pfSense SSH password (use --pfsense-key instead when possible).",
    )
    parser.add_argument(
        "--pfsense-iface",
        default="em1",
        metavar="IFACE",
        help="pfSense LAN interface name (e.g. em0, em1, vmx0). Default: em1",
    )
    parser.add_argument(
        "--voip-queue",
        default="voip_hi",
        metavar="QUEUE",
        help="ALTQ queue name for VoIP traffic on pfSense. Default: voip_hi",
    )
    parser.add_argument(
        "--flow-ttl",
        type=int,
        default=30,
        metavar="SECONDS",
        help="Seconds before a VoIP flow rule auto-expires. Default: 30",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print pfSense rules to stdout instead of applying them (safe testing mode).",
    )
    parser.add_argument(
        "--test-ssh",
        action="store_true",
        help="Test SSH connection to pfSense and exit.",
    )

    return parser


# ══════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    # ── --list-ifaces ─────────────────────────────────────────────────────
    if args.list_ifaces:
        list_interfaces()
        return

    # ── Normal run ────────────────────────────────────────────────────────
    print_banner()

    # 1. Load model
    from classifier import TrafficClassifier
    clf = TrafficClassifier(model_dir=args.model_dir)

    # 2. Setup pfSense agent (optional)
    agent = None
    if args.pfsense_ip:
        from pfsense_agent import PfSenseAgent
        agent = PfSenseAgent(
            host      = args.pfsense_ip,
            user      = args.pfsense_user,
            key_path  = args.pfsense_key,
            password  = args.pfsense_password,
            iface     = args.pfsense_iface,
            queue     = args.voip_queue,
            ttl       = args.flow_ttl,
            dry_run   = args.dry_run,
        )
        if args.test_ssh:
            agent.test_connection()
            return
        # Quick connectivity check before starting
        if not args.dry_run:
            print("🔌  Testing SSH connection to pfSense...")
            if not agent.test_connection():
                print("\n⚠️   Continuing WITHOUT pfSense agent (connection failed).")
                print("    Fix the SSH issue or use --dry-run to test rule generation.")
                agent = None
    elif args.test_ssh:
        print("❌  --test-ssh requires --pfsense-ip to be set.")
        return
    
    # 2. Create sniffer
    from sniffer import Sniffer
    engine = Sniffer(
        classifier   = clf,
        device_ip    = args.device,
        idle_timeout = args.idle_timeout,
        iface        = args.iface,
        agent        = agent ,  # we added this 
    )

    # 3. Start  (blocks until Ctrl+C)
    engine.start()


if __name__ == "__main__":
    main()
