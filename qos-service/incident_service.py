import json
import os
import threading
import time
from datetime import datetime, timezone

POLICY_FILE       = os.getenv("QOS_POLICY_FILE",        "/app/policy.json")
TRAFFIC_CLASS_FILE = os.getenv("QOS_TRAFFIC_CLASS_FILE", "/app/traffic_classes.json")

incident_seq: int = 0
active_incidents: dict = {}
incident_history: list = []
self_heal_actions: list = []
self_heal_seq: int = 0

# Auto-heal mode: when True, high/critical incidents are handled without human input
auto_heal_enabled: bool = False
_auto_heal_thread = None


# ── Incident lifecycle ─────────────────────────────────────────────────────────

def open_incident(instance: str, alert_type: str, severity: str, details: dict):
    global incident_seq
    key = (instance, alert_type)
    if key in active_incidents:
        return
    incident_seq += 1
    incident = {
        "id":         incident_seq,
        "instance":   instance,
        "alert_type": alert_type,
        "severity":   severity,
        "status":     "open",
        "opened_at":  datetime.now(timezone.utc).isoformat(),
        "resolved_at": None,
        "details":    details,
    }
    active_incidents[key] = incident
    incident_history.append(incident)


def resolve_incident(instance: str, alert_type: str, details: dict):
    key = (instance, alert_type)
    incident = active_incidents.get(key)
    if not incident:
        return
    incident["status"]             = "resolved"
    incident["resolved_at"]        = datetime.now(timezone.utc).isoformat()
    incident["resolution_details"] = details
    active_incidents.pop(key, None)


# ── Remediation plan builder ───────────────────────────────────────────────────

def build_remediation_plan(incident: dict) -> list:
    alert_type = incident.get("alert_type", "")
    instance   = incident.get("instance", "unknown")
    if alert_type == "priority_risk_high":
        return [
            f"Reclassify {instance} → bulk (lowest priority) to protect critical traffic",
            f"Reduce priority weight for {instance} by 0.3 in QoS policy",
            "Run traceroute and interface error check for upstream hop",
        ]
    if alert_type == "forecast_breach_soon":
        return [
            f"Preemptively reclassify {instance} → bulk to free bandwidth headroom",
            "Increase monitoring frequency for RTT/jitter for next 10 minutes",
            "Alert NOC — predicted breach window opening",
        ]
    if alert_type == "bufferbloat":
        return [
            f"Reclassify {instance} → bulk to reduce queue occupancy",
            f"Reduce priority weight for {instance} to limit throughput",
            "Enable AQM (FQ-CoDel) on egress interface",
        ]
    if alert_type == "under_buffering":
        return [
            f"Reclassify {instance} → best_effort (balanced buffer allocation)",
            "Increase burst tolerance — review token-bucket shaping config",
            f"Check packet drops on interfaces upstream of {instance}",
        ]
    return [
        f"Collect diagnostics and verify reachability for {instance}",
        "Check interface utilization and packet error counters",
        "Escalate to network operations engineer",
    ]


def _target_class(alert_type: str) -> str:
    """Return the traffic class to apply for each alert type."""
    return {
        "priority_risk_high":  "bulk",
        "forecast_breach_soon": "bulk",
        "bufferbloat":         "bulk",
        "under_buffering":     "best_effort",
    }.get(alert_type, "best_effort")


# ── Actual execution: write to policy/traffic_class files ─────────────────────

def _execute_action(action: dict) -> tuple[bool, str]:
    """
    Modifies traffic_classes.json and policy.json to apply the remediation.
    Returns (success, message).
    """
    instance   = action.get("instance", "")
    alert_type = action.get("alert_type", "")
    new_class  = _target_class(alert_type)

    try:
        # 1. Update traffic class
        with open(TRAFFIC_CLASS_FILE, "r") as f:
            tc = json.load(f)

        original_class = tc.get("instance_class_map", {}).get(instance, tc.get("default_class", "best_effort"))
        action["original_class"] = original_class
        tc.setdefault("instance_class_map", {})[instance] = new_class

        with open(TRAFFIC_CLASS_FILE, "w") as f:
            json.dump(tc, f, indent=2)

        # 2. Reduce priority weight in policy
        with open(POLICY_FILE, "r") as f:
            policy = json.load(f)

        overrides = policy.setdefault("instance_overrides", {})
        original_weight = overrides.get(instance, {}).get("weight", policy.get("default_weight", 1.0))
        action["original_weight"] = original_weight
        new_weight = max(0.1, round(original_weight * 0.5, 3))
        overrides[instance] = {"weight": new_weight, "auto_heal": True}

        with open(POLICY_FILE, "w") as f:
            json.dump(policy, f, indent=2)

        msg = f"Reclassified {instance}: {original_class} → {new_class}, weight {original_weight:.2f} → {new_weight:.2f}"
        return True, msg

    except Exception as e:
        return False, f"Execution failed: {e}"


def _rollback_action(action: dict) -> tuple[bool, str]:
    """Restores the original traffic class and priority weight."""
    instance        = action.get("instance", "")
    original_class  = action.get("original_class")
    original_weight = action.get("original_weight")

    if not original_class:
        return False, "No original class stored — cannot rollback"

    try:
        with open(TRAFFIC_CLASS_FILE, "r") as f:
            tc = json.load(f)
        tc.setdefault("instance_class_map", {})[instance] = original_class
        with open(TRAFFIC_CLASS_FILE, "w") as f:
            json.dump(tc, f, indent=2)

        if original_weight is not None:
            with open(POLICY_FILE, "r") as f:
                policy = json.load(f)
            overrides = policy.setdefault("instance_overrides", {})
            overrides[instance] = {"weight": original_weight, "auto_heal": False}
            with open(POLICY_FILE, "w") as f:
                json.dump(policy, f, indent=2)

        return True, f"Rolled back {instance} → {original_class}, weight restored to {original_weight}"

    except Exception as e:
        return False, f"Rollback failed: {e}"


# ── Self-heal runner ───────────────────────────────────────────────────────────

def run_self_heal_once(max_actions: int = 5) -> dict:
    global self_heal_seq
    created = []
    now = datetime.now(timezone.utc).isoformat()

    for incident in list(active_incidents.values())[:max_actions]:
        # Skip if action already exists for this incident
        already = any(
            a.get("incident_id") == incident.get("id") and a.get("status") not in ("rolled_back", "rejected")
            for a in self_heal_actions
        )
        if already:
            continue

        self_heal_seq += 1
        severity = incident.get("severity", "low")
        is_auto  = auto_heal_enabled and severity in ("high", "critical")

        action = {
            "id":               self_heal_seq,
            "timestamp":        now,
            "mode":             "autonomous" if is_auto else "manual",
            "status":           "proposed",
            "approval_state":   "pending",
            "approved_by":      None,
            "approved_at":      None,
            "executed_at":      None,
            "rolled_back_at":   None,
            "rejection_reason": None,
            "execution_notes":  None,
            "original_class":   None,
            "original_weight":  None,
            "incident_id":      incident.get("id"),
            "instance":         incident.get("instance"),
            "alert_type":       incident.get("alert_type"),
            "severity":         severity,
            "steps":            build_remediation_plan(incident),
        }

        if is_auto:
            # Auto-approve
            action["approval_state"] = "approved"
            action["approved_by"]    = "system"
            action["approved_at"]    = now
            action["status"]         = "approved"
            # Auto-execute
            success, msg = _execute_action(action)
            action["status"]          = "executed" if success else "failed"
            action["executed_at"]     = now
            action["execution_notes"] = msg

        self_heal_actions.append(action)
        created.append(action)

    return {"status": "ok", "created_actions": len(created), "actions": created}


def _auto_heal_loop():
    while auto_heal_enabled:
        try:
            run_self_heal_once()
        except Exception:
            pass
        time.sleep(30)


def set_auto_heal(enabled: bool):
    global auto_heal_enabled, _auto_heal_thread
    auto_heal_enabled = enabled
    if enabled and (_auto_heal_thread is None or not _auto_heal_thread.is_alive()):
        _auto_heal_thread = threading.Thread(target=_auto_heal_loop, daemon=True)
        _auto_heal_thread.start()


# ── Query helpers ──────────────────────────────────────────────────────────────

def incidents_snapshot() -> dict:
    return {
        "status":        "ok",
        "active_count":  len(active_incidents),
        "history_count": len(incident_history),
        "active":        list(active_incidents.values()),
        "history":       incident_history[-100:],
    }


def active_incidents_list() -> list:
    return list(active_incidents.values())


def incident_history_tail(limit: int = 50) -> list:
    return incident_history[-limit:]


def self_heal_actions_tail(limit: int = 100) -> list:
    return self_heal_actions[-limit:]


# ── Action decision handler ────────────────────────────────────────────────────

def update_self_heal_action(action_id: int, decision: str, actor: str = "operator", notes: str = "") -> dict:
    target = next((a for a in self_heal_actions if int(a.get("id", -1)) == int(action_id)), None)
    if not target:
        return {"status": "error", "message": f"action {action_id} not found"}

    now      = datetime.now(timezone.utc).isoformat()
    decision = decision.lower().strip()

    if decision == "approve":
        target["approval_state"] = "approved"
        target["approved_by"]    = actor
        target["approved_at"]    = now
        target["status"]         = "approved"
        target["rejection_reason"] = None

    elif decision == "reject":
        target["approval_state"]   = "rejected"
        target["status"]           = "rejected"
        target["rejection_reason"] = notes or "rejected by operator"

    elif decision == "execute":
        if target.get("approval_state") != "approved":
            return {"status": "error", "message": "action must be approved before execute"}
        success, msg = _execute_action(target)
        target["status"]          = "executed" if success else "failed"
        target["executed_at"]     = now
        target["execution_notes"] = msg

    elif decision == "rollback":
        if target.get("status") != "executed":
            return {"status": "error", "message": "action must be executed before rollback"}
        success, msg = _rollback_action(target)
        target["status"]          = "rolled_back" if success else "failed"
        target["rolled_back_at"]  = now
        target["execution_notes"] = msg

    else:
        return {"status": "error", "message": f"unsupported decision '{decision}'"}

    return {"status": "ok", "action": target}
