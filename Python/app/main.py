from datetime import date
from fastapi.responses import JSONResponse

import pandas as pd

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile
)

from app.config import MODEL_NAME

from app.data_loader import (
    read_table,
    parse_products
)

from app.data_preparation import (
    prepare_dataset
)

from app.model import (
    train_model
)

from app.forecasting import (
    forecast_product
)

# ============================================
# СОЗДАНИЕ FASTAPI
# ============================================
class UTF8JSONResponse(JSONResponse):

    media_type = "application/json; charset=utf-8"

app = FastAPI(

    title="Sales Forecast API",

    description=(
        "API для прогнозирования продаж товаров "
        "с помощью машинного обучения Random Forest"
    ),

    version="1.0.0",

    default_response_class=UTF8JSONResponse

)

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):

    return UTF8JSONResponse(

        content={
            "detail": exc.detail
        },

        status_code=exc.status_code,

        headers=exc.headers

    )

# ============================================
# ПРОВЕРКА РАБОТОСПОСОБНОСТИ
# ============================================

@app.get("/")
def root():

    return {

        "status": "API работает",

        "message": "Sales Forecast API is running",

        "model": MODEL_NAME

    }

# ============================================
# ОСНОВНОЙ POST-МЕТОД ПРОГНОЗИРОВАНИЯ
# ============================================

"/forecast"
async def create_forecast(

    table_file: UploadFile = File(...),

    products_file: UploadFile = File(...),

    forecast_date: date = Form(...)

):

    """
    Основной метод прогнозирования продаж.

    Получает:

    1. Таблицу для обучения.
    2. Массив идентификаторов товаров.
    3. Дату прогнозирования.

    Возвращает:

    1. Метрики качества модели.
    2. Прогнозы продаж товаров.
    """

    # ========================================
    # 1. ПОЛУЧЕНИЕ ВХОДНЫХ ФАЙЛОВ
    # ========================================

    table_bytes = await table_file.read()

    products_bytes = await products_file.read()

    # ========================================
    # 2. ЧТЕНИЕ ОБУЧАЮЩЕЙ ТАБЛИЦЫ
    # ========================================

    df = read_table(

        file_bytes=table_bytes,

        filename=table_file.filename

    )

    # ========================================
    # 3. ПОДГОТОВКА ТАБЛИЦЫ
    # ========================================

    df = prepare_dataset(df)

    # ========================================
    # 4. ПОЛУЧЕНИЕ МАССИВА ТОВАРОВ
    # ========================================

    products = parse_products(
        products_bytes
    )

    # ========================================
    # 5. ПРОВЕРКА НАЛИЧИЯ ТОВАРОВ
    # ========================================

    available_products = set(
        df["ИдТовара"].unique()
    )

    unknown_products = [

        original_id

        for original_id, normalized_id in products

        if normalized_id not in available_products

    ]

    if unknown_products:

        raise HTTPException(

            status_code=400,

            detail=(
                "Некорректный товар: "
                + ", ".join(
                    map(str, unknown_products)
                )
            )

        )

    # ========================================
    # 6. ПРОВЕРКА ДАТЫ ПРОГНОЗА
    # ========================================

    last_dataset_date = (
        df["Дата"]
        .max()
        .date()
    )

    if forecast_date <= last_dataset_date:

        raise HTTPException(

            status_code=422,

            detail=(
                "Дата прогноза должна быть позднее "
                "последней даты обучающей таблицы: "
                f"{last_dataset_date}"
            )

        )

    # Проверяем, что у каждого товара есть
    # история до даты прогнозирования

    for original_id, normalized_id in products:

        product_rows = df[


df["ИдТовара"] == normalized_id
        ]

        if product_rows.empty:

            raise HTTPException(
                status_code=400,
                detail="Некорректный товар"
            )

        product_last_date = (
            product_rows["Дата"]
            .max()
            .date()
        )

        if forecast_date <= product_last_date:

            raise HTTPException(

                status_code=422,

                detail=(
                    f"Дата прогноза для товара "
                    f"{original_id} должна быть позднее "
                    f"последней даты его истории: "
                    f"{product_last_date}"
                )

            )

    # ========================================
    # 7. ОБУЧЕНИЕ RANDOM FOREST
    # ========================================

    model, metrics = train_model(
        df
    )

    # ========================================
    # 8. ПРОГНОЗИРОВАНИЕ ТОВАРОВ
    # ========================================

    predictions = []

    for original_id, normalized_id in products:

        # Получаем историю конкретного товара
        product_rows = df[
            df["ИдТовара"] == normalized_id
        ].copy()

        # Выполняем прогноз
        predicted_sales = forecast_product(

            model=model,

            product_rows=product_rows,

            forecast_date=forecast_date

        )

        # Сохраняем результат
        predictions.append({

            "Товар": original_id,

            "ПродажиНаДату": round(
                predicted_sales,
                2
            )

        })

    # ========================================
    # 9. ВОЗВРАТ JSON
    # ========================================

    return {

        "Статус": "Успешно",

        "Модель": MODEL_NAME,

        "ДатаПрогноза": forecast_date.isoformat(),

        "МетрикиМодели": metrics,

        "Прогнозы": predictions

    }

# ============================================
# ЗАПУСК API
# ============================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        "app.main:app",

        host="127.0.0.1",

        port=8000,

        reload=True

    )