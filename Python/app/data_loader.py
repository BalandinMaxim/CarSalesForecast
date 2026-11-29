import json

from io import BytesIO
from pathlib import Path

import pandas as pd

from fastapi import HTTPException

# ============================================
# ЧТЕНИЕ ОБУЧАЮЩЕЙ ТАБЛИЦЫ
# ============================================

def read_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """
    Читает обучающую таблицу из двоичных данных.

    Поддерживаемые форматы:
    - XLSX
    - XLSM
    - CSV
    """

    if not file_bytes:

        raise HTTPException(
            status_code=422,
            detail="Передан пустой файл таблицы"
        )

    extension = Path(filename or "").suffix.lower()

    try:

        # Чтение Excel
        if extension in [".xlsx", ".xlsm"] or file_bytes[:2] == b"PK":

            return pd.read_excel(
                BytesIO(file_bytes),
                engine="openpyxl"
            )

        # Чтение CSV
        if extension == ".csv" or not extension:

            last_error = None

            for encoding in ["utf-8-sig", "cp1251"]:

                try:

                    return pd.read_csv(
                        BytesIO(file_bytes),
                        sep=None,
                        engine="python",
                        encoding=encoding
                    )

                except Exception as error:

                    last_error = error

            raise ValueError(
                f"Не удалось прочитать CSV: {last_error}"
            )

        raise ValueError(
            "Неподдерживаемый формат файла. "
            "Используйте XLSX или CSV."
        )

    except HTTPException:

        raise

    except Exception as error:

        raise HTTPException(
            status_code=422,
            detail=f"Ошибка чтения таблицы: {str(error)}"
        )

# ============================================
# ЧТЕНИЕ МАССИВА ТОВАРОВ
# ============================================

def parse_products(file_bytes: bytes):
    """
    Получает бинарные данные JSON-файла
    и извлекает идентификаторы товаров.
    """

    if not file_bytes:

        raise HTTPException(
            status_code=422,
            detail="Передан пустой массив товаров"
        )

    try:

        products = json.loads(
            file_bytes.decode("utf-8-sig")
        )

    except Exception:

        raise HTTPException(
            status_code=422,
            detail="Не удалось прочитать JSON-массив товаров"
        )

    if not isinstance(products, list) or not products:

        raise HTTPException(
            status_code=422,
            detail="Массив товаров должен быть непустым списком"
        )

    result = []

    for item in products:

        product_id = None

        if isinstance(item, dict):

            for key, value in item.items():

                normalized_key = (
                    str(key)
                    .strip()
                    .lower()
                    .replace("*", "")
                    .replace(" ", "")
                )

                if normalized_key in [
                    "идтовара",
                    "id",
                    "productid"
                ]:

                    product_id = value
                    break

        elif isinstance(item, (str, int, float)):

            product_id = item

        else:

            raise HTTPException(
                status_code=422,
                detail="Некорректный формат элемента массива товаров"
            )

        if product_id is None or isinstance(product_id, bool):

            raise HTTPException(
                status_code=422,
                detail="Некорректный идентификатор товара"
            )

        if isinstance(product_id, float):

            if not product_id.is_integer():

                raise HTTPException(
                    status_code=422,
                    detail="Идентификатор товара должен быть целым числом или строкой"
                )

            product_id = int(product_id)

        normalized_id = str(product_id).strip()

        if not normalized_id:

            raise HTTPException(


status_code=422,
                detail="Идентификатор товара не может быть пустым"
            )

        result.append(
            (product_id, normalized_id)
        )

    return result