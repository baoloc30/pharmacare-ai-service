import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import uvicorn

app = FastAPI(title="PharmaCare AI Forecasting Service", version="2.1.0")

# Lấy API Key từ biến môi trường trên Render (mặc định dùng key test nếu chạy local)
API_SECRET_KEY = os.getenv("AI_API_KEY", "pharmacare_secret_2026")

class DailySale(BaseModel):
    date: str
    quantity: float

class MedicineItemRequest(BaseModel):
    medicine_id: int
    medicine_name: str
    sales_history: List[DailySale]

class BatchForecastRequest(BaseModel):
    items: List[MedicineItemRequest]
    forecast_days: int = 14

def verify_api_key(x_api_key: Optional[str]):
    if x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid API Key")

def build_training_arrays(sales_history: List[DailySale]):
    """Trả về (dates_parsed, quantities_array, X_train, y_train) tối ưu tốc độ."""
    records = sorted(
        ((pd.Timestamp(x.date), float(x.quantity)) for x in sales_history),
        key=lambda r: r[0],
    )
    dates = [r[0] for r in records]
    qty_arr = np.array([r[1] for r in records], dtype=np.float64)

    n = len(qty_arr)
    # Cần ít nhất 8 điểm để có đủ lag_1, lag_2, lag_7 và tối thiểu vài mẫu huấn luyện
    if n < 10:
        return dates, qty_arr, None, None

    dows = np.array([d.dayofweek for d in dates], dtype=np.float64)

    # Tạo feature từ index t = 7..n-1 (tương ứng lag_7 hợp lệ)
    start_idx = 7
    idx = np.arange(start_idx, n)

    lag_1 = qty_arr[idx - 1]
    lag_2 = qty_arr[idx - 2]
    lag_7 = qty_arr[idx - 7]

    # Trung bình trượt 7 ngày trước thời điểm t: [t-7 .. t-1]
    csum = np.concatenate(([0.0], np.cumsum(qty_arr)))
    rolling_mean_7 = (csum[idx] - csum[idx - 7]) / 7.0

    X_train = np.column_stack([dows[idx], lag_1, lag_2, lag_7, rolling_mean_7])
    y_train = qty_arr[idx]
    return dates, qty_arr, X_train, y_train

def run_single_forecast(item: MedicineItemRequest, forecast_days: int):
    if not item.sales_history:
        return {
            "medicine_id": item.medicine_id,
            "model_name": "Zero-History Fast Path",
            "total_forecast": 0,
            "recommended_daily_demand": 0.0,
            "trend": "ỔN ĐỊNH",
            "mae": 0.0,
        }

    dates, qty_arr, X_train, y_train = build_training_arrays(item.sales_history)
    total_qty = float(np.sum(qty_arr))

    # Fast Path 1: Không có doanh số trong toàn bộ chuỗi
    if total_qty <= 0.0:
        return {
            "medicine_id": item.medicine_id,
            "model_name": "Random Forest Regressor (Zero-Sales Fast Path)",
            "total_forecast": 0,
            "recommended_daily_demand": 0.0,
            "trend": "ỔN ĐỊNH",
            "mae": 0.0,
        }

    # Fast Path 2: Dữ liệu quá ngắn để huấn luyện lag chuỗi thời gian
    if X_train is None or len(y_train) < 3:
        avg_daily = float(np.mean(qty_arr))
        total_forecast = int(round(avg_daily * forecast_days))
        return {
            "medicine_id": item.medicine_id,
            "model_name": "Moving Average Fallback (Insufficient History)",
            "total_forecast": total_forecast,
            "recommended_daily_demand": round(avg_daily, 2),
            "trend": "ỔN ĐỊNH",
            "mae": 0.0,
        }

    model = RandomForestRegressor(
        n_estimators=25,
        max_depth=5,
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    train_preds = model.predict(X_train)
    mae = float(mean_absolute_error(y_train, train_preds))

    # Dự báo cuốn chiếu bằng list + numpy
    history_list = qty_arr.tolist()
    last_dow = int(dates[-1].dayofweek)
    future_sum = 0.0

    for step in range(1, forecast_days + 1):
        dow = float((last_dow + step) % 7)
        val_lag_1 = history_list[-1]
        val_lag_2 = history_list[-2]
        val_lag_7 = history_list[-7]
        val_rolling_7 = sum(history_list[-7:]) / 7.0

        x_future = np.array([[dow, val_lag_1, val_lag_2, val_lag_7, val_rolling_7]], dtype=np.float64)
        pred_val = max(0.0, round(float(model.predict(x_future)[0]), 1))

        future_sum += pred_val
        history_list.append(pred_val)

    total_forecast = int(round(future_sum))
    daily_demand = round(total_forecast / forecast_days, 2) if forecast_days > 0 else 0.0

    recent_7_avg = float(np.mean(qty_arr[-7:])) if len(qty_arr) >= 7 else float(np.mean(qty_arr))
    if recent_7_avg == 0.0:
        trend = "TĂNG MẠNH" if daily_demand > 0 else "ỔN ĐỊNH"
    else:
        growth_rate = (daily_demand - recent_7_avg) / recent_7_avg
        if growth_rate >= 0.15:
            trend = "TĂNG MẠNH"
        elif growth_rate <= -0.15:
            trend = "GIẢM DỐC"
        else:
            trend = "ỔN ĐỊNH"

    return {
        "medicine_id": item.medicine_id,
        "model_name": "Random Forest Regressor (Time-Series Features)",
        "total_forecast": total_forecast,
        "recommended_daily_demand": daily_demand,
        "trend": trend,
        "mae": round(mae, 2),
    }

@app.get("/")
@app.get("/health")
def health_check():
    return {"status": "ok", "service": "PharmaCare AI Forecasting"}

@app.post("/api/predict-batch")
def predict_batch(req: BatchForecastRequest, x_api_key: Optional[str] = Header(None)):
    verify_api_key(x_api_key)
    results = {
        str(item.medicine_id): run_single_forecast(item, req.forecast_days)
        for item in req.items
    }
    return {"success": True, "predictions": results}

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)