import re

import numpy as np
import pandas as pd

from fastapi import HTTPException

from app.config import (
    REQUIRED_COLUMNS,
    COLUMN_ALIASES,
    NUMERIC_FEATURES
)

# ============================================
# НОРМАЛИЗАЦИЯ НАЗВАНИЙ СТОЛБЦОВ
# ============================================

def normalize_column_name(value):
    """
    Удаляет пробелы, звёздочки и лишние символы
    из названий столбцов.

    Например:
    ИдТовара*  -> идтовара
    лаг3*дня   -> лаг3дня
    """

    return re.sub(
        r"[^0-9a-zа-яё]",
        "",
        str(value).casefold()
    )

# ============================================
# НОРМАЛИЗАЦИЯ ИДЕНТИФИКАТОРА ТОВАРА
# ============================================

def normalize_id(value):
    """
    Приводит идентификатор товара к строке.

    123     -> "123"
    123.0   -> "123"
    "123"   -> "123"
    """

    if value is None or pd.isna(value):

        return None

    if isinstance(value, (float, np.floating)):

        if not np.isfinite(value):

            return None

        if float(value).is_integer():

            return str(int(value))

    if isinstance(value, (int, np.integer)):

        return str(value)

    text = str(value).strip()

    if not text:

        return None

    text = re.sub(
        r"^(-?\d+)\.0+$",
        r"\1",
        text
    )

    return text

# ============================================
# ПРЕОБРАЗОВАНИЕ ЧИСЛОВЫХ ЗНАЧЕНИЙ
# ============================================

def to_numeric_series(series):
    """
    Преобразует значения столбца в числа.

    Поддерживает десятичную запятую.
    """

    values = (
        series.astype("string")
        .str.replace(",", ".", regex=False)
    )

    return pd.to_numeric(
        values,
        errors="coerce"
    )

# ============================================
# ПРЕОБРАЗОВАНИЕ ДНЯ НЕДЕЛИ
# ============================================

def normalize_weekday_series(series):
    """
    Приводит числовые значения дня недели к строкам.

    Например:
    1   -> "1"
    1.0 -> "1"

    Если день недели указан текстом,
    оставляет текстовое представление.
    """

    numeric = to_numeric_series(series)

    not_empty = series.notna()

    if not_empty.any() and numeric[not_empty].notna().all():

        return (
            numeric.round()
            .astype("Int64")
            .astype(str)
            .replace("<NA>", "Неизвестно")
        )

    return (
        series.fillna("Неизвестно")
        .astype(str)
        .str.strip()
    )

# ============================================
# ОСНОВНАЯ ПОДГОТОВКА ТАБЛИЦЫ
# ============================================

def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Подготавливает входную таблицу для машинного обучения.

    1. Нормализует названия столбцов.
    2. Проверяет обязательные столбцы.
    3. Преобразует дату.
    4. Преобразует идентификаторы товаров.
    5. Преобразует числовые признаки.
    6. Удаляет некорректные строки.
    7. Сортирует данные по дате.
    """

    if df.empty:

        raise HTTPException(
            status_code=422,
            detail="Переданная таблица не содержит данных"
        )

    # ----------------------------------------
    # 1. НОРМАЛИЗАЦИЯ НАЗВАНИЙ СТОЛБЦОВ
    # ----------------------------------------

    rename_columns = {}

    for column in df.columns:

        normalized = normalize_column_name(column)

        if normalized in COLUMN_ALIASES:

            rename_columns[column] = COLUMN_ALIASES[normalized]

    df = df.rename(
        columns=rename_columns
    )

    # Проверка дублирующихся столбцов
    if df.columns.duplicated().any():

        duplicate_columns = (
            df.columns[df.columns.duplicated()]
            .tolist()
        )

        raise HTTPException(
            status_code=422,
            detail=f"В таблице обнаружены повторяющиеся столбцы: {duplicate_columns}"
        )

    # ----------------------------------------
    # 2. ПРОВЕРКА ОБЯЗАТЕЛЬНЫХ СТОЛБЦОВ
    # ----------------------------------------

    missing_columns = [


column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        raise HTTPException(
            status_code=422,
            detail=(
                "Отсутствуют необходимые столбцы: "
                f"{missing_columns}"
            )
        )

    # Оставляем только нужные столбцы
    df = df[REQUIRED_COLUMNS].copy()

    # ----------------------------------------
    # 3. ПРЕОБРАЗОВАНИЕ ДАТЫ
    # ----------------------------------------

    df["Дата"] = pd.to_datetime(
        df["Дата"],
        errors="coerce",
        dayfirst=True
    ).dt.normalize()

    # ----------------------------------------
    # 4. ПРЕОБРАЗОВАНИЕ ID ТОВАРА
    # ----------------------------------------

    df["ИдТовара"] = (
        df["ИдТовара"]
        .apply(normalize_id)
    )

    # ----------------------------------------
    # 5. КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ
    # ----------------------------------------

    df["НазваниеТовара"] = (
        df["НазваниеТовара"]
        .fillna("Неизвестно")
        .astype(str)
        .str.strip()
    )

    df["ДеньНедели"] = normalize_weekday_series(
        df["ДеньНедели"]
    )

    df["ФлагАкции"] = (
        df["ФлагАкции"]
        .fillna("Неизвестно")
        .astype(str)
        .str.strip()
    )

    # ----------------------------------------
    # 6. ЧИСЛОВЫЕ ПРИЗНАКИ
    # ----------------------------------------

    for column in NUMERIC_FEATURES:

        df[column] = to_numeric_series(
            df[column]
        )

        df[column] = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Проверяем наличие хотя бы одного числа
        if not df[column].notna().any():

            raise HTTPException(
                status_code=422,
                detail=(
                    f"Столбец {column} "
                    "не содержит числовых данных"
                )
            )

    # ----------------------------------------
    # 7. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ
    # ----------------------------------------

    df["Продажи"] = to_numeric_series(
        df["Продажи"]
    )

    df["Продажи"] = df["Продажи"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # ----------------------------------------
    # 8. УДАЛЕНИЕ НЕКОРРЕКТНЫХ СТРОК
    # ----------------------------------------

    df = df.dropna(
        subset=[
            "Дата",
            "ИдТовара",
            "Продажи"
        ]
    )

    if df.empty:

        raise HTTPException(
            status_code=422,
            detail=(
                "После обработки таблица не содержит "
                "данных для обучения"
            )
        )

    # ----------------------------------------
    # 9. СОРТИРОВКА
    # ----------------------------------------

    df = df.sort_values(
        by=["Дата", "ИдТовара"]
    ).reset_index(drop=True)

    return df