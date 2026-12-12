"""Точка входа FastAPI: health-check и endpoint прогнозирования."""

from datetime import date

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.config import API_VERSION, AVAILABLE_MODELS
from app.data_loader import parse_products, read_table
from app.data_preparation import prepare_dataset
from app.forecasting import forecast_product
from app.model import train_model

class UTF8JSONResponse(JSONResponse):
    """JSON-ответ с явно указанной кодировкой UTF-8."""

    media_type = "application/json; charset=utf-8"

app = FastAPI(
    title="Sales Forecast API",
    description=(
        "API информационной системы прогнозирования продаж автомобилей. "
        "Поддерживаются Random Forest и Gradient Boosting."
    ),
    version=API_VERSION,
    default_response_class=UTF8JSONResponse,
)

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return UTF8JSONResponse(
        content={"detail": exc.detail},
        status_code=exc.status_code,
        headers=exc.headers,
    )

@app.get("/")
def root():
    return {
        "status": "API работает",
        "message": "Sales Forecast API is running",
        "version": API_VERSION,
        "models": AVAILABLE_MODELS,
    }

@app.get("/health")
def health_check():
    """Лёгкая проверка доступности сервиса без обучения модели."""
    return {
        "status": "ok",
        "service": "sales-forecast-api",
        "version": API_VERSION,
        "available_models": AVAILABLE_MODELS,
    }

"/forecast"
async def create_forecast(
    table_file: UploadFile = File(...),
    products_file: UploadFile = File(...),
    forecast_date: date = Form(...),
):
    """Обучает обе модели, выбирает лучшую по MAPE и прогнозирует товары."""
    table_bytes = await table_file.read()
    products_bytes = await products_file.read()

    df = read_table(table_bytes, table_file.filename or "training.xlsx")
    df = prepare_dataset(df)
    products = parse_products(products_bytes)

    available_products = set(df["ИдТовара"].unique())
    unknown_products = [
        original_id
        for original_id, normalized_id in products
        if normalized_id not in available_products
    ]
    if unknown_products:
        raise HTTPException(
            status_code=400,
            detail="Некорректный товар: " + ", ".join(map(str, unknown_products)),
        )

    last_dataset_date = df["Дата"].max().date()
    if forecast_date <= last_dataset_date:
        raise HTTPException(
            status_code=422,
            detail=(
                "Дата прогноза должна быть позднее последней даты "
                f"обучающей таблицы: {last_dataset_date}"
            ),
        )

    for original_id, normalized_id in products:
        product_rows = df[df["ИдТовара"] == normalized_id]
        if product_rows.empty:
            raise HTTPException(status_code=400, detail="Некорректный товар")
        product_last_date = product_rows["Дата"].max().date()
        if forecast_date <= product_last_date:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Дата прогноза для товара {original_id} должна быть позднее "
                    f"последней даты его истории: {product_last_date}"
                ),
            )

    model, metrics, selected_model_name = train_model(df)

    predictions = []
    for original_id, normalized_id in products:
        product_rows = df[df["ИдТовара"] == normalized_id].copy()
        predicted_sales = forecast_product(model, product_rows, forecast_date)
        predictions.append(
            {
                "Товар": original_id,
                "ПродажиНаДату": round(float(predicted_sales), 2),
            }
        )

    return {
        "Статус": "Успешно",
        "Модель": selected_model_name,
        "ДатаПрогноза": forecast_date.isoformat(),
        "МетрикиМодели": metrics,
        "Прогнозы": predictions,
    }

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)