import os
import json
import html
import requests
import markdown
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from groq import Groq

QOS_SERVICE_URL = os.getenv("QOS_SERVICE_URL", "http://qos-service:8000")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# llama-3.3-70b-versatile for quality daily/weekly reports
# llama-3.1-8b-instant for low-latency incident briefs
DAILY_MODEL = os.getenv("GROQ_DAILY_MODEL", "llama-3.3-70b-versatile")
INCIDENT_MODEL = os.getenv("GROQ_INCIDENT_MODEL", "llama-3.1-8b-instant")

app = FastAPI(title="QoS Report Service")

# Last generated report stored in memory per report type
_report_cache: dict = {}

TEMPLATE_PATH = Path(__file__).parent / "templates" / "report.html"
_TEMPLATE_HTML: str = TEMPLATE_PATH.read_text(encoding="utf-8")

# Single Groq client reused across all requests
_groq: Groq | None = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# ---------------------------------------------------------------------------
# Groq helpers
# ---------------------------------------------------------------------------

def _call_groq(system_prompt: str, user_prompt: str, model: str) -> str:
    if not _groq:
        raise RuntimeError("GROQ_API_KEY is not set")
    response = _groq.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1024,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _eta_str(val) -> str:
    if val is None or val == -1.0:
        return "stable"
    if val == -2.0:
        return "improving"
    return f"{float(val):.1f} min"


def _build_daily_prompt(data: dict) -> str:
    summary = data.get("summary", {})
    instances = data.get("instances", [])
    active_alerts = data.get("active_alerts", [])
    active_incidents = data.get("active_incidents", [])
    thresholds = data.get("policy", {}).get("thresholds", {})

    notable = [
        i for i in instances
        if i.get("risk_score", 0) > 0.1
        or i.get("congestion_detected")
        or i.get("forecast_risk_score", 0) > 0.2
    ]

    lines = [
        f"Network QoS Health Report — {data.get('generated_at_utc', 'unknown')}",
        "",
        "## SUMMARY",
        f"- Instances monitored: {summary.get('instances_seen', 0)}",
        f"- Average risk score: {summary.get('avg_risk_score', 0):.3f}  (0=healthy, 1=critical)",
        f"- Average forecast risk: {summary.get('avg_forecast_risk_score', 0):.3f}",
        f"- Active alerts: {summary.get('active_alert_count', 0)}",
        f"- Active incidents: {len(active_incidents)}",
        "",
        "## SLA THRESHOLDS",
        f"- RTT: {thresholds.get('rtt_ms', 130)} ms",
        f"- Jitter: {thresholds.get('jitter_ms', 25)} ms",
        f"- Bandwidth utilization: {thresholds.get('bandwidth', 85)}%",
        "",
        "## ACTIVE ALERTS",
    ]

    if active_alerts:
        for a in active_alerts:
            lines.append(
                f"- [{a.get('severity', '').upper()}] "
                f"{a.get('instance')}: {a.get('alert_type')}"
            )
    else:
        lines.append("None")

    lines += ["", "## NOTABLE INSTANCES (risk > 0.1 or congested)"]

    if notable:
        for inst in notable[:25]:
            sig = inst.get("signals", {})
            breach = inst.get("predicted_breach_minutes", {})
            lines += [
                "",
                f"### {inst.get('instance')}",
                f"  Traffic class: {inst.get('traffic_class')} | "
                f"Priority weight: {inst.get('combined_priority_weight', 1.0):.2f}",
                f"  Risk: {inst.get('risk_score', 0):.3f} | "
                f"Forecast risk: {inst.get('forecast_risk_score', 0):.3f} | "
                f"Congested: {inst.get('congestion_detected', False)}",
                f"  RTT: {sig.get('rtt_ms', 0):.1f} ms | "
                f"Jitter: {sig.get('jitter_ms', 0):.1f} ms | "
                f"Bandwidth: {sig.get('bandwidth_utilization', 0):.1f}%",
                f"  Packet loss: {sig.get('packet_loss_rate', 0) * 100:.3f}% | "
                f"Error rate: {sig.get('error_rate', 0) * 100:.3f}%",
                f"  Breach ETA — RTT: {_eta_str(breach.get('rtt_ms'))}, "
                f"Jitter: {_eta_str(breach.get('jitter_ms'))}, "
                f"BW: {_eta_str(breach.get('bandwidth'))}",
            ]
        omitted = len(instances) - len(notable)
        if omitted > 0:
            lines.append(f"\n({omitted} instance(s) with risk < 0.1 omitted)")
    else:
        lines.append("All instances are within normal parameters.")

    return "\n".join(lines)


def _build_incident_prompt(incident: dict, all_history: list) -> str:
    instance = incident.get("instance")
    related = [
        r for r in all_history
        if r.get("instance") == instance and r.get("id") != incident.get("id")
    ][:5]

    lines = [
        "Network Incident Brief",
        "",
        "## INCIDENT",
        f"- ID: {incident.get('id')}",
        f"- Instance: {instance}",
        f"- Type: {incident.get('alert_type')}",
        f"- Severity: {incident.get('severity')}",
        f"- Opened at: {incident.get('opened_at')}",
        f"- Status: {incident.get('status')}",
        f"- Details: {json.dumps(incident.get('details', {}), indent=2)}",
    ]

    if related:
        lines += ["", "## RECENT HISTORY FOR THIS INSTANCE (last 5)"]
        for r in related:
            lines.append(
                f"- [{r.get('severity')}] {r.get('alert_type')} "
                f"at {r.get('opened_at')} — {r.get('status')}"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_DAILY_SYSTEM = """You are a senior network operations engineer at an ISP writing a daily QoS health summary.

Rules:
- Lead with the most critical finding. If there are no issues, say so clearly and briefly.
- Use plain language suitable for both NOC operators and management.
- Structure your response with these exact sections:
  1. **Executive Summary** (2-3 sentences, business impact framing)
  2. **Critical Issues** (if any — instance name, severity, recommended action)
  3. **Forecast Risks** (instances approaching SLA breach within 30 minutes)
  4. **Recommended Actions** (ranked by urgency, be specific)
  5. **Overall Health Assessment** (one sentence verdict)
- Do not invent data that is not in the metrics provided.
- If all metrics are healthy, write a brief positive confirmation. Do not pad.
- Use markdown formatting."""

_INCIDENT_SYSTEM = """You are a NOC engineer writing a concise incident brief for network operations.

Rules:
- Maximum 200 words.
- Structure: What happened | Likely cause | Immediate action | What to watch next
- Use plain technical language.
- Do not speculate beyond what the data shows.
- Use markdown formatting."""


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

def _esc(value) -> str:
    return html.escape(str(value))


def _render_html(
    title: str,
    generated_at: str,
    summary: dict,
    active_alerts: list,
    instances: list,
    narrative_md: str,
) -> str:
    narrative_html = markdown.markdown(narrative_md, extensions=["tables"])

    alert_rows = ""
    if active_alerts:
        for a in active_alerts:
            sev = a.get("severity", "")
            alert_rows += (
                f"<tr>"
                f"<td>{_esc(a.get('instance', ''))}</td>"
                f"<td>{_esc(a.get('alert_type', ''))}</td>"
                f"<td class='sev-{_esc(sev)}'>{_esc(sev)}</td>"
                f"</tr>"
            )
    else:
        alert_rows = "<tr><td colspan='3'>No active alerts</td></tr>"

    instance_rows = ""
    if instances:
        for i in instances:
            sig = i.get("signals", {})
            risk = float(i.get("risk_score", 0))
            risk_cls = (
                "risk-high" if risk > 0.6
                else "risk-med" if risk > 0.3
                else "risk-ok"
            )
            congested = i.get("congestion_detected", False)
            instance_rows += (
                f"<tr>"
                f"<td>{_esc(i.get('instance', ''))}</td>"
                f"<td>{_esc(i.get('traffic_class', ''))}</td>"
                f"<td>{_esc(round(i.get('combined_priority_weight', 1.0), 2))}</td>"
                f"<td class='{risk_cls}'>{_esc(round(risk, 3))}</td>"
                f"<td>{_esc(round(float(i.get('forecast_risk_score', 0)), 3))}</td>"
                f"<td>{'YES' if congested else 'no'}</td>"
                f"<td>{_esc(round(sig.get('rtt_ms', 0), 1))}</td>"
                f"<td>{_esc(round(sig.get('jitter_ms', 0), 1))}</td>"
                f"<td>{_esc(round(sig.get('bandwidth_utilization', 0), 1))}</td>"
                f"</tr>"
            )
    else:
        instance_rows = "<tr><td colspan='9'>No instance data yet</td></tr>"

    return (
        _TEMPLATE_HTML
        .replace("__TITLE__", _esc(title))
        .replace("__GENERATED_AT__", _esc(generated_at))
        .replace("__INSTANCES_SEEN__", str(summary.get("instances_seen", 0)))
        .replace("__AVG_RISK__", f"{summary.get('avg_risk_score', 0):.3f}")
        .replace("__AVG_FORECAST_RISK__", f"{summary.get('avg_forecast_risk_score', 0):.3f}")
        .replace("__ACTIVE_ALERT_COUNT__", str(summary.get("active_alert_count", 0)))
        .replace("__ALERT_ROWS__", alert_rows)
        .replace("__INSTANCE_ROWS__", instance_rows)
        .replace("__AI_NARRATIVE__", narrative_html)
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "groq_configured": bool(GROQ_API_KEY)}


@app.get("/report/daily")
def daily_report_json():
    """Fetch live data from qos-service, generate AI narrative, return JSON."""
    try:
        resp = requests.get(f"{QOS_SERVICE_URL}/report/daily", timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch from qos-service: {e}")

    try:
        prompt = _build_daily_prompt(data)
        narrative = _call_groq(_DAILY_SYSTEM, prompt, DAILY_MODEL)
    except Exception as e:
        narrative = f"[AI narrative unavailable: {e}]"

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": data.get("summary", {}),
        "active_alerts": data.get("active_alerts", []),
        "instances": data.get("instances", []),
        "ai_narrative": narrative,
    }
    _report_cache["daily"] = result
    return result


@app.get("/report/daily/view", response_class=HTMLResponse)
def daily_report_view():
    """Generate and render the daily report as HTML."""
    report = daily_report_json()
    html_content = _render_html(
        title="QoS Daily Report",
        generated_at=report["generated_at_utc"],
        summary=report["summary"],
        active_alerts=report["active_alerts"],
        instances=report["instances"],
        narrative_md=report["ai_narrative"],
    )
    return HTMLResponse(content=html_content)


@app.get("/report/daily/cached", response_class=HTMLResponse)
def daily_report_cached():
    """Return the last generated daily report without calling Groq again."""
    report = _report_cache.get("daily")
    if not report:
        raise HTTPException(status_code=404, detail="No cached report — call /report/daily/view first")
    html_content = _render_html(
        title="QoS Daily Report (cached)",
        generated_at=report["generated_at_utc"],
        summary=report["summary"],
        active_alerts=report["active_alerts"],
        instances=report["instances"],
        narrative_md=report["ai_narrative"],
    )
    return HTMLResponse(content=html_content)


@app.get("/report/incident/{incident_id}")
def incident_report_json(incident_id: str):
    """Generate an AI incident brief for a specific incident ID."""
    try:
        resp = requests.get(f"{QOS_SERVICE_URL}/incidents", timeout=10)
        resp.raise_for_status()
        incidents_data = resp.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch incidents: {e}")

    active = incidents_data.get("active", [])
    history = incidents_data.get("history", [])
    all_incidents = active + history

    incident = next((i for i in all_incidents if str(i.get("id")) == str(incident_id)), None)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")

    try:
        prompt = _build_incident_prompt(incident, history)
        narrative = _call_groq(_INCIDENT_SYSTEM, prompt, INCIDENT_MODEL)
    except Exception as e:
        narrative = f"[AI narrative unavailable: {e}]"

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "incident": incident,
        "ai_narrative": narrative,
    }


@app.get("/report/incident/{incident_id}/view", response_class=HTMLResponse)
def incident_report_view(incident_id: str):
    """Render an incident brief as HTML."""
    report = incident_report_json(incident_id)
    incident = report["incident"]

    summary = {
        "instances_seen": 1,
        "avg_risk_score": incident.get("details", {}).get("risk_score", 0),
        "avg_forecast_risk_score": 0,
        "active_alert_count": 1,
    }
    html_content = _render_html(
        title=f"Incident Brief — {incident.get('instance')} / {incident.get('alert_type')}",
        generated_at=report["generated_at_utc"],
        summary=summary,
        active_alerts=[{
            "instance": incident.get("instance"),
            "alert_type": incident.get("alert_type"),
            "severity": incident.get("severity"),
        }],
        instances=[],
        narrative_md=report["ai_narrative"],
    )
    return HTMLResponse(content=html_content)
