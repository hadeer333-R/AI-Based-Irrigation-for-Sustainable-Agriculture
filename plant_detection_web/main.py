from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

history = []

@app.post("/update_data")
async def update_data(data: dict):
    data["timestamp"] = datetime.now().strftime("%H:%M:%S")

    data.setdefault("soilMoisture", -1)
    data.setdefault("waterLevel", -1)
    data.setdefault("temperature", -1)

    history.append(data)
    if len(history) > 50:
        history.pop(0)
    return {"status": "received"}

@app.get("/get_data")
async def get_data():
    return history[-1] if history else {}

@app.get("/get_history")
async def get_history():
    return history

@app.get("/start_pump")
async def start_pump():
    print("🚰 The pump has been requested to be started! ")
    return {"status": "pump_started"}

import uvicorn

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)


app.mount("/static",StaticFiles(directory="static"),name="static")
@app.get("/")
def read_root():
    return FileResponse("static/index.html")