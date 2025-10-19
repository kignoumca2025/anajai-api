from flask import Flask, request, jsonify
from werkzeug.middleware.proxy_fix import ProxyFix
import joblib
import os
import math

# --------- App & model ----------
app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

MODEL_PATH = os.getenv("MODEL_PATH", "risk_model.joblib")
model = joblib.load(MMODEL_PATH := MODEL_PATH)  # load once on startup

# --------- Helpers ----------
def clip100(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        x = math.nan
    if math.isnan(x):
        return 0.0
    return max(0.0, min(100.0, x))

def advice_from(r: float) -> str:
    if r <= 30: return 'SAFE: Keep bin closed & dry.'
    if r <= 60: return 'CAUTION: Check moisture, run fan if needed.'
    return 'RISK: Dry grains, ventilate, inspect for pests.'

def horizon_hours(r: float) -> int:
    return 48 if r <= 30 else (18 if r <= 60 else 6)

def f(q, name):
    v = q.get(name, None)
    if v is None:
        raise ValueError(f"missing '{name}'")
    try:
        return float(v)
    except Exception:
        raise ValueError(f"'{name}' must be a number")

# --------- Routes ----------
@app.get("/health")
def health():
    return {"ok": True, "model": os.path.basename(MMODEL_PATH)}, 200

@app.get("/predict")
def predict():
    try:
        t = f(request.args, 'temp')
        h = f(request.args, 'hum')
        g = f(request.args, 'gas')
        p = float(request.args.get('pir', 0))

        # shape: [ [t, h, g, p] ]
        r = model.predict([[t, h, g, p]])[0]   # expects a numeric (0-100)
        r = clip100(r)

        return jsonify({
            'risk': round(r, 1),
            'horizon_hr': horizon_hours(r),
            'advice': advice_from(r)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == "__main__":
    # Local dev server (Flask). In production use gunicorn (see below).
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
