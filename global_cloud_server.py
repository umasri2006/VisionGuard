import json
import logging
import winsound
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string

logging.basicConfig(filename="global_enterprise_database.txt", level=logging.INFO, 
                    format="%(asctime)s - [CENTRAL CLOUD CONTROL] - %(message)s")

app = Flask(__name__)
live_alerts_database = []

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>VisionGuard HQ - Global Command Matrix</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
        header { display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #1e293b; padding-bottom: 15px; margin-bottom: 20px; }
        h1 { color: #38bdf8; margin: 0; font-size: 24px; letter-spacing: 1px; }
        .badge { background: #ef4444; color: white; padding: 4px 10px; font-size: 12px; border-radius: 12px; font-weight: bold; animation: pulse 1.5s infinite; }
        @keyframes pulse { 0% { opacity: 0.6; } 50% { opacity: 1; } 100% { opacity: 0.6; } }
        .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }
        .card { background: #1e293b; border-radius: 8px; padding: 20px; border-left: 5px solid #ef4444; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3); }
        .card.warning { border-left-color: #f97316; }
        .time { font-size: 11px; color: #94a3b8; margin-bottom: 8px; }
        .meta { font-size: 14px; margin: 5px 0; color: #cbd5e1; }
        strong { color: #ffffff; }
        .empty { text-align: center; color: #64748b; margin-top: 50px; font-size: 18px; width: 100%; grid-column: 1/-1; }
    </style>
    <script>
        setInterval(function(){
            window.location.reload();
        }, 1000);
    </script>
</head>
<body>
    <header>
        <h1>🌍 VISIONGUARD MULTINATIONAL HQ COMMAND CENTER</h1>
        <div class="badge">LIVE FEED MONITORING ACTIVE</div>
    </header>
    
    <div class="grid">
        {% if not alerts %}
            <div class="empty">🛰️ Waiting for telemetry stream packets from regional retail outlets...</div>
        {% endif %}
        
        {% for alert in alerts %}
            <div class="card {% if alert.risk_score < 90 %}warning{% endif %}">
                <div class="time">⏱️ Received: {{ alert.timestamp }}</div>
                <h3 style="margin: 0 0 10px 0; color: {% if alert.risk_score >= 90 %}#ef4444{% else %}#f97316{% endif %};">
                    {{ alert.alert_type.replace('_', ' ') }}
                </h3>
                <div class="meta">🏢 <strong>Store ID:</strong> {{ alert.store_id }}</div>
                <div class="meta">🎥 <strong>Node ID:</strong> {{ alert.cam_id }}</div>
                <div class="meta">👤 <strong>Suspect Target ID:</strong> {{ alert.customer_id }}</div>
                <div class="meta">📊 <strong>Confidence Level:</strong> {{ alert.risk_score }}%</div>
            </div>
        {% endfor %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET'])
def render_dashboard():
    return render_template_string(DASHBOARD_HTML, alerts=live_alerts_database)

@app.route('/api/telemetry', methods=['POST'])
def receive_telemetry():
    data = request.json
    if not data: return jsonify({"status": "REJECTED"}), 400

    data["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    score = data.get("risk_score", 0)

    live_alerts_database.insert(0, data)
    
    if len(live_alerts_database) > 12:
        live_alerts_database.pop()

    if score >= 90:
        print(f"\n[🚨 CRITICAL INTERCEPTION ALERT] Dispatching to Web Dashboard Matrix...")
        winsound.Beep(2000, 300)
        logging.critical(f"BREACH RECORDED - Store: {data.get('store_id')} | Target ID: {data.get('customer_id')}")
    elif score >= 70:
        print(f"[⚠️ WARNING REGISTER EXCEPTION] Logging checkout variance tracking log...")
        logging.warning(f"POS DISCREPANCY - Store: {data.get('store_id')} | Target ID: {data.get('customer_id')}")

    return jsonify({"status": "PROCESSED", "routing_node": "AWS-HYD-PRIMARY"}), 200

if __name__ == "__main__":
    app.run(host="localhost", port=5000, debug=True)