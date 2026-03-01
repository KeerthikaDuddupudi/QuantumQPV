from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import json
import asyncio
import random
import joblib
import pandas as pd

from main import simulate_live

app = FastAPI()

# ---------------- CORS ----------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
def home():
    return Path("index.html").read_text()


# ---------------- ML MODEL ----------------
model = joblib.load("ml/qpv_ml_model.pkl")

label_map = {
    0: "SAFE",
    1: "INTERCEPT_ATTACK",
    2: "REPLAY_ATTACK"
}


# ---------------- GLOBAL STATE ----------------
mode = "random"

control_params = {
    "noise_level": 0.05,
    "loss_prob": 0.08,
    "attack_strength": 0.3,
    "delay_offset": 1e-6
}


# ---------------- MODE CONTROL ----------------
@app.post("/set_mode")
async def set_mode(request: Request):
    global mode
    data = await request.json()
    mode = data.get("mode", "random")
    return {"message": f"Mode changed to {mode}", "mode": mode}


@app.post("/set_control")
async def set_control(request: Request):
    global control_params
    data = await request.json()

    control_params = {
        "noise_level": float(data.get("noise_level", 0.05)),
        "loss_prob": float(data.get("loss_prob", 0.08)),
        "attack_strength": float(data.get("attack_strength", 0.3)),
        "delay_offset": float(data.get("delay_offset", 1e-6))
    }

    return {
        "message": "Control parameters updated",
        "params": control_params
    }


# ---------------- STREAM ----------------
@app.get("/stream")
async def stream_data():

    async def event_generator():
        global mode, control_params

        while True:

            if mode == "random":
                params = {
                    "noise_level": random.uniform(0.01, 0.1),
                    "loss_prob": random.uniform(0.05, 0.15),
                    "attack_strength": random.uniform(0, 0.6),
                    "delay_offset": random.uniform(0, 5e-6)
                }
            else:
                params = control_params

            results = simulate_live(**params)

            df = pd.DataFrame([results])
            prediction = model.predict(df)[0]

            status = "normal" if prediction == 0 else "spoof"

            data = {
                "status": status,
                "qber": round(results["QBER"], 4),
                "detection_rate": round(results["Detection_Rate"], 4),
                "avg_delay": round(results["Avg_Delay"], 6),
                "delay_deviation": round(results["Delay_Deviation"], 6),
                "noise_probability": round(results["Noise_Probability"], 4),
                "loss_probability": round(results["Loss_Probability"], 4),
                "attack_type": label_map[prediction],
                "mode": mode
            }

            yield f"data: {json.dumps(data)}\n\n"

            await asyncio.sleep(2)

    return StreamingResponse(event_generator(), media_type="text/event-stream")