import os


def esc(value) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load_template(name: str) -> str:
    template_dir = os.getenv("QOS_TEMPLATE_DIR", "/app/templates")
    path = os.path.join(template_dir, name)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return f"<html><body><h1>Template missing: {esc(name)}</h1></body></html>"


def render_daily_report_html(report: dict, summary: dict, alert_rows: str, instance_rows: str) -> str:
    html = load_template("daily_report.html")
    html = html.replace("__GENERATED_AT__", esc(report.get("generated_at_utc", "")))
    html = html.replace("__INSTANCES_SEEN__", esc(summary.get("instances_seen", 0)))
    html = html.replace("__AVG_RISK__", esc(summary.get("avg_risk_score", 0.0)))
    html = html.replace("__AVG_FORECAST_RISK__", esc(summary.get("avg_forecast_risk_score", 0.0)))
    html = html.replace("__ACTIVE_ALERT_COUNT__", esc(summary.get("active_alert_count", 0)))
    html = html.replace("__ALERT_ROWS__", alert_rows)
    html = html.replace("__INSTANCE_ROWS__", instance_rows)
    return html


def render_incidents_html(active_count: int, history_count: int, active_rows: str, history_rows: str) -> str:
    html = load_template("incidents.html")
    html = html.replace("__ACTIVE_COUNT__", esc(active_count))
    html = html.replace("__HISTORY_COUNT__", esc(history_count))
    html = html.replace("__ACTIVE_ROWS__", active_rows)
    html = html.replace("__HISTORY_ROWS__", history_rows)
    return html


def render_self_heal_html(rows: str) -> str:
    html = load_template("self_heal.html")
    html = html.replace("__ROWS__", rows)
    return html
