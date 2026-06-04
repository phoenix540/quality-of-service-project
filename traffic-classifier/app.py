import os
import time
import threading
import requests
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from classifier import classify_devices, update_configs

QOS_SERVICE_URL   = os.getenv("QOS_SERVICE_URL", "http://qos-service:8000")
CLASSIFY_INTERVAL = int(os.getenv("CLASSIFY_INTERVAL_SECONDS", "60"))

app = FastAPI(title="Traffic Classifier")

# Latest results — written by background thread, read by API
_state: dict = {
    "classifications": {},
    "last_run_at": None,
    "last_run_duration_s": None,
    "status": "pending",
}
_lock = threading.Lock()


def _get_known_instances() -> list[str]:
    try:
        r = requests.get(f"{QOS_SERVICE_URL}/congestion", timeout=5)
        r.raise_for_status()
        return list(r.json().get("instances", {}).keys())
    except Exception as e:
        print(f"  [classifier] Could not fetch instances from qos-service: {e}")
        return []


def _run_once():
    instances = _get_known_instances()
    if not instances:
        print("  [classifier] No instances to classify, skipping.")
        return

    print(f"  [classifier] Classifying {len(instances)} instance(s): {instances}")
    t0 = time.time()
    classifications = classify_devices(instances)
    elapsed = round(time.time() - t0, 1)

    update_configs(classifications)

    with _lock:
        _state["classifications"] = classifications
        _state["last_run_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _state["last_run_duration_s"] = elapsed
        _state["status"] = "ok"

    print(f"  [classifier] Done in {elapsed}s. Results:")
    for instance, info in classifications.items():
        print(
            f"    {instance:30s} → {info['device_type']:30s} "
            f"class={info['traffic_class']:12s} "
            f"weight={info['priority_weight']}  "
            f"activity={info['activity']}  "
            f"signals={info['signals']}"
        )


def _background_loop():
    # Initial delay — wait for qos-service to be ready
    time.sleep(15)
    while True:
        try:
            _run_once()
        except Exception as e:
            print(f"  [classifier] Unexpected error: {e}")
            with _lock:
                _state["status"] = f"error: {e}"
        time.sleep(CLASSIFY_INTERVAL)


threading.Thread(target=_background_loop, daemon=True).start()


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    with _lock:
        return {
            "status": _state["status"],
            "last_run_at": _state["last_run_at"],
            "last_run_duration_s": _state["last_run_duration_s"],
            "devices_classified": len(_state["classifications"]),
        }


@app.get("/classifications")
def get_classifications():
    with _lock:
        return {
            "last_run_at": _state["last_run_at"],
            "devices": _state["classifications"],
        }


_CLASS_COLORS = {
    "critical_app": ("#dc2626", "#fef2f2"),
    "voip":         ("#7c3aed", "#f5f3ff"),
    "streaming":    ("#2563eb", "#eff6ff"),
    "gaming":       ("#d97706", "#fffbeb"),
    "best_effort":  ("#16a34a", "#f0fdf4"),
}
_ACTIVITY_BADGE = {
    "4K Streaming":  "#dc2626",
    "HD Streaming":  "#ea580c",
    "Gaming":        "#7c3aed",
    "Active":        "#2563eb",
    "Light Browsing":"#16a34a",
    "Idle":          "#6b7280",
}


def _build_html(classifications: dict, last_run_at: str | None) -> str:
    if not classifications:
        cards_html = '<p style="color:#6b7280;text-align:center;padding:40px">No devices classified yet — waiting for the next run.</p>'
    else:
        cards = []
        for instance, info in sorted(classifications.items()):
            tc = info.get("traffic_class", "best_effort")
            border_color, bg_color = _CLASS_COLORS.get(tc, ("#6b7280", "#f9fafb"))
            activity = info.get("activity", "")
            act_color = _ACTIVITY_BADGE.get(activity, "#6b7280")
            weight = info.get("priority_weight", 1.0)
            total_mbps = info.get("total_mbps", 0.0)
            rtt = info.get("rtt_ms", 0.0)
            jitter = info.get("jitter_ms", 0.0)
            loss = info.get("loss_pct", 0.0)
            signals = info.get("signals", [])
            device_type = info.get("device_type", "Unknown")
            classified_at = info.get("classified_at", "")

            signal_tags = "".join(
                f'<span style="display:inline-block;background:#e5e7eb;border-radius:4px;'
                f'padding:2px 8px;font-size:11px;margin:2px;color:#374151">{s}</span>'
                for s in signals
            )
            bar_pct = min(int(weight / 3.0 * 100), 100)

            cards.append(f"""
<div style="background:{bg_color};border-left:4px solid {border_color};border-radius:8px;
            padding:18px 22px;margin-bottom:16px;box-shadow:0 1px 3px rgba(0,0,0,.08)">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px">
    <div>
      <div style="font-size:17px;font-weight:600;color:#111827">{device_type}</div>
      <div style="font-size:12px;color:#6b7280;margin-top:2px">{instance}</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <span style="background:{act_color};color:#fff;border-radius:99px;padding:3px 12px;font-size:12px;font-weight:500">{activity}</span>
      <span style="background:{border_color};color:#fff;border-radius:99px;padding:3px 12px;font-size:12px;font-weight:500">{tc.replace("_"," ").title()}</span>
    </div>
  </div>
  <div style="display:flex;gap:32px;margin-top:14px;flex-wrap:wrap">
    <div>
      <div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em">Priority Weight</div>
      <div style="font-size:15px;font-weight:600;color:#111827">{weight}</div>
      <div style="width:120px;height:6px;background:#e5e7eb;border-radius:3px;margin-top:4px">
        <div style="width:{bar_pct}%;height:6px;background:{border_color};border-radius:3px"></div>
      </div>
    </div>
    <div>
      <div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em">{"Bandwidth" if total_mbps > 0 else "RTT / Jitter"}</div>
      <div style="font-size:15px;font-weight:600;color:#111827">{"%.2f Mbps" % total_mbps if total_mbps > 0 else "%.1f ms ±%.1f ms" % (rtt, jitter)}</div>
      {f'<div style="font-size:11px;color:#dc2626">loss {loss:.1f}%</div>' if loss > 0 else ''}
    </div>
    <div>
      <div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em">Last Classified</div>
      <div style="font-size:13px;color:#374151">{classified_at}</div>
    </div>
  </div>
  <div style="margin-top:12px">{signal_tags}</div>
</div>""")
        cards_html = "\n".join(cards)

    run_line = f"Last run: <strong>{last_run_at}</strong>" if last_run_at else "No run yet."
    count = len(classifications)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Traffic Classifier</title>
  <style>
    *{{box-sizing:border-box;margin:0;padding:0}}
    body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
         background:#f3f4f6;color:#111827;padding:32px 16px}}
    .header{{max-width:860px;margin:0 auto 28px}}
    .header h1{{font-size:24px;font-weight:700}}
    .header p{{font-size:14px;color:#6b7280;margin-top:4px}}
    .meta{{display:flex;gap:24px;margin-top:12px;flex-wrap:wrap}}
    .meta-chip{{background:#fff;border:1px solid #e5e7eb;border-radius:6px;
               padding:6px 14px;font-size:13px;color:#374151}}
    .cards{{max-width:860px;margin:0 auto}}
    .refresh{{max-width:860px;margin:24px auto 0;text-align:right;font-size:12px;color:#9ca3af}}
  </style>
</head>
<body>
  <div class="header">
    <h1>Device Classifications</h1>
    <p>Auto-updated every 60 s &mdash; {run_line}</p>
    <div class="meta">
      <span class="meta-chip">&#128257; {count} device{"s" if count != 1 else ""} classified</span>
      <span class="meta-chip">&#9679; <a href="/classifications" style="color:#2563eb;text-decoration:none">JSON API</a></span>
      <form method="post" action="/classify/now" style="display:inline">
        <button style="background:#2563eb;color:#fff;border:none;border-radius:6px;
                       padding:6px 14px;font-size:13px;cursor:pointer">&#9654; Run now</button>
      </form>
    </div>
  </div>
  <div class="cards">
    {cards_html}
  </div>
  <p class="refresh">Page auto-refreshes every 60 s</p>
  <script>setTimeout(()=>location.reload(),60000)</script>
</body>
</html>"""


@app.get("/classifications/view", response_class=HTMLResponse)
def classifications_view():
    with _lock:
        html = _build_html(_state["classifications"], _state["last_run_at"])
    return HTMLResponse(content=html)


@app.post("/classify/now")
def classify_now():
    """Trigger an immediate classification run (non-blocking)."""
    threading.Thread(target=_run_once, daemon=True).start()
    return {"status": "started"}
