from datetime import date, timedelta

import numpy as np
import pandas as pd

from fastapi import HTTPException

from app.config import (
    FEATURES,
    RUSSIAN_WEEKDAYS,
    WEEKDAY_ALIASES
)

def normalize_text(value):

    return (
        str(value)
        .strip()
        .casefold()
        .replace(" ", "")
    )

def get_weekday_value(product_rows, target_date: date):

    values = product_rows["ДеньНедели"]

    numeric = pd.to_numeric(
        values,
        errors="coerce"
    )

    valid = numeric.notna()

    if valid.any():

        dates = product_rows.loc[
            valid,
            "Дата"
        ]

        actual_values = (
            numeric.loc[valid]
            .round()
            .astype(int)
            .to_numpy()
        )

        # Понедельник = 0
        python_values = (
            dates.dt.dayofweek
            .to_numpy()
        )

        score_python = np.mean(
            actual_values == python_values
        )

        # Понедельник = 1
        iso_values = (
            dates.dt.isocalendar()["day"]
            .astype(int)
            .to_numpy()
        )

        score_iso = np.mean(
            actual_values == iso_values
        )

        if score_iso > score_python:

            return str(
                target_date.isoweekday()
            )

        return str(
            target_date.weekday()
        )

    target_weekday = target_date.weekday()

    for value in values.dropna().astype(str).unique():

        normalized = normalize_text(value)

        weekday_number = WEEKDAY_ALIASES.get(
            normalized
        )

        if weekday_number == target_weekday:

            return value

    return RUSSIAN_WEEKDAYS[target_weekday]

def get_previous_sales(history, target_day):

    if target_day in history:

        return float(
            history[target_day]
        )

    return np.nan

def get_mean_sales_7_days(history, current_day):

    values = []

    for offset in range(1, 8):

        previous_day = (
            current_day - timedelta(days=offset)
        )

        if previous_day in history:

            values.append(
                history[previous_day]
            )

    if not values:

        return np.nan

    return float(
        np.mean(values)
    )

def forecast_product(
    model,
    product_rows: pd.DataFrame,
    forecast_date: date
):

    if product_rows.empty:

        raise HTTPException(
            status_code=400,
            detail="Некорректный товар"
        )

    # Сортировка по дате
    product_rows = (
        product_rows
        .sort_values("Дата")
        .drop_duplicates(
            subset=["Дата"],
            keep="last"
        )
        .copy()
    )

    history = {}

    for _, row in product_rows.iterrows():

        current_date = pd.Timestamp(
            row["Дата"]
        ).date()

        history[current_date] = float(
            row["Продажи"]
        )

    if not history:

        raise HTTPException(
            status_code=422,
            detail="У товара отсутствует история продаж"
        )

    # Последняя историческая дата
    last_date = max(history)

    if forecast_date <= last_date:

        raise HTTPException(
            status_code=422,
            detail=(
                "Дата прогноза должна быть позднее "
                f"последней даты товара: {last_date}"
            )
        )

    template = product_rows.iloc[-1]

    # Начинаем со следующего дня
    current_day = (
        last_date + timedelta(days=1)
    )

    predicted_sales = None

    while current_day <= forecast_date:

        row_features = {

            feature: template[feature]

            for feature in FEATURES

        }

        row_features["ДеньНедели"] = (
            get_weekday_value(
                product_rows,
                current_day
            )
        )

        row_features["Месяц"] = (
            current_day.month
        )

        row_features["Лаг1День"] = (
            get_previous_sales(
                history,
                current_day - timedelta(days=1)
            )
        )

        row_features["Лаг3Дня"] = (
            get_previous_sales(
                history,
                current_day - timedelta(days=3)
            )
        )

        row_features["Лаг7Дней"] = (
            get_previous_sales(
                history,
                current_day - timedelta(days=7)
            )
        )

        row_features["СреднееЗа7Дней"] = (
            get_mean_sales_7_days(
                history,
                current_day
            )
        )

        prediction_data = pd.DataFrame(
            [row_features],
            columns=FEATURES
        )

        predicted_sales = float(
            model.predict(
                prediction_data
            )[0]
        )

        predicted_sales = max(
            0.0,
            predicted_sales
        )

        history[current_day] = predicted_sales

        # Переходим к следующему дню
        current_day += timedelta(days=1)

    return predicted_sales