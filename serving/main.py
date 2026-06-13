from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
import time
import asyncio
import uuid

app = FastAPI(title="Probabilistic Demand Forecasting Platform")

# InMemory Mock for Redis/db for this demo
jobs = {}

class ForecastRequest(BaseModel):
    product_id: str
    store_id: str
    horizon_days: int = 28
    confidence_levels: List[float] = [0.8, 0.95]

class BatchRequest(BaseModel):
    requests: List[ForecastRequest]

@app.get("/")
def read_root():
    return {"status": "online", "version": "1.0.0"}

@app.post("/forecast/product")
async def get_forecast(request: ForecastRequest):
    # Mocking ensemble forecast logic
    # In production, this would call model.predict()
    horizon = request.horizon_days
    base_forecast = np.random.uniform(10, 50, horizon).tolist()
    
    intervals = {}
    for cl in request.confidence_levels:
        offset = (1 - cl) * 10
        intervals[f"{int(cl*100)}%"] = {
            "lower": [max(0, x - offset) for x in base_forecast],
            "upper": [x + offset for x in base_forecast]
        }
        
    return {
        "product_id": request.product_id,
        "store_id": request.store_id,
        "point_forecast": base_forecast,
        "intervals": intervals,
        "model_used": "Ensemble(TFT+LGBM)",
        "feature_importance": {"promo": 0.4, "lag_7": 0.3, "temp": 0.2, "weekend": 0.1}
    }

async def process_batch(job_id: str, requests: List[ForecastRequest]):
    jobs[job_id]["status"] = "processing"
    for i, req in enumerate(requests):
        await asyncio.sleep(0.1) # Simulate work
        jobs[job_id]["progress"] = (i + 1) / len(requests)
    jobs[job_id]["status"] = "completed"

@app.post("/forecast/batch")
async def batch_forecast(request: BatchRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "queued", "progress": 0.0}
    background_tasks.add_task(process_batch, job_id, request.requests)
    return {"job_id": job_id}

@app.get("/forecast/job/{job_id}")
async def get_job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]

@app.get("/inventory/recommendations/{store_id}")
async def get_inventory_recommendations(store_id: str):
    # Mocking inventory engine results
    return [
        {"product_id": "PROD_001", "name": "Soft Drink", "current_stock": 50, 
         "reorder_point": 120, "safety_stock": 30, "risk": "HIGH", "action": "REORDER"},
        {"product_id": "PROD_042", "name": "Ice Cream", "current_stock": 200, 
         "reorder_point": 80, "safety_stock": 40, "risk": "LOW", "action": "HOLD"}
    ]

@app.websocket("/forecast/stream/{product_id}/{store_id}")
async def websocket_forecast_stream(websocket: WebSocket, product_id: str, store_id: str):
    await websocket.accept()
    steps = ["Fetching historical data", "Engineering features", "Running TFT model", 
             "Applying Conformal Prediction", "Calculating Inventory Bounds"]
    for step in steps:
        await asyncio.sleep(0.5)
        await websocket.send_json({"step": step, "status": "done"})
    await websocket.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
