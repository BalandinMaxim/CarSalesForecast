import re

import numpy as np
import pandas as pd
from fastapi import HTTPException

from app.config import COLUMN_ALIASES, NUMERIC_FEATURES, REQUIRED_COLUMNS

def normalize_column_name(value) -> str:
    return re.sub(r"[^0-9a-zа-яё]", "", str(value).casefold())

def normalize_id(value):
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
    text = re.sub(r"^(-?\d+)\.0+$", r"\1", text)
    return text

def to_numeric_series(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.replace(",", ".", regex=False)
    return pd.to_numeric(values, errors="coerce")

def normalize_weekday_series(series: pd.Series) -> pd.Series:
    numeric = to_numeric_series(series)
    not_empty = series.notna()
    if not_empty.any() and numeric[not_empty].notna().all():
        return (
            numeric.round()
            .astype("Int64")
            .astype(str)
            .replace("<NA>", "Неизвестно")
        )
    return series.fillna("Неизвестно").astype(str).str.strip()

def parse_date_series(series: pd.Series) -> pd.Series:
    """Разбирает ISO-даты и локальные даты отдельно, без неоднозначности dayfirst."""
    values = series.astype("string").str.strip()
    iso_mask = values.str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])", na=False)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(
            values.loc[iso_mask], errors="coerce", dayfirst=False
        )

    non_iso_mask = ~iso_mask
    if non_iso_mask.any():
        parsed.loc[non_iso_mask] = pd.to_datetime(
            values.loc[non_iso_mask], errors="coerce", dayfirst=True
        )

    return parsed.dt.normalize()

def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise HTTPException(status_code=422, detail="Переданная таблица не содержит данных")

    rename_columns = {}
    for column in df.columns:
        normalized = normalize_column_name(column)
        if normalized in COLUMN_ALIASES:
            rename_columns[column] = COLUMN_ALIASES[normalized]
    df = df.rename(columns=rename_columns)

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise HTTPException(
            status_code=422,
            detail=f"В таблице обнаружены повторяющиеся столбцы: {duplicates}",
        )

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Отсутствуют необходимые столбцы: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    df["Дата"] = parse_date_series(df["Дата"])
    df["ИдТовара"] = df["ИдТовара"].apply(normalize_id)
    df["НазваниеТовара"] = df["НазваниеТовара"].fillna("Неизвестно").astype(str).str.strip()
    df["ДеньНедели"] = normalize_weekday_series(df["ДеньНедели"])
    df["ФлагАкции"] = df["ФлагАкции"].fillna("Неизвестно").astype(str).str.strip()

    for column in NUMERIC_FEATURES:
        df[column] = to_numeric_series(df[column]).replace([np.inf, -np.inf], np.nan)
        if not df[column].notna().any():
            raise HTTPException(
                status_code=422,
                detail=f"Столбец {column} не содержит числовых данных",
            )

    df["Продажи"] = to_numeric_series(df["Продажи"]).replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Дата", "ИдТовара", "Продажи"])
    if df.empty:
        raise HTTPException(
            status_code=422,
            detail="После обработки таблица не содержит данных для обучения",
        )

    df = df.sort_values(by=["Дата", "ИдТовара"]).reset_index(drop=True)
    return df