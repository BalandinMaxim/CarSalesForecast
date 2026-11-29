from datetime import date, timedelta

import numpy as np
import pandas as pd

from fastapi import HTTPException

from app.config import (
    FEATURES,
    RUSSIAN_WEEKDAYS,
    WEEKDAY_ALIASES
)

# ============================================
# НОРМАЛИЗАЦИЯ ТЕКСТА
# ============================================

def normalize_text(value):
    """
    Приводит текст к единому формату
    для сравнения названий дней недели.
    """

    return (
        str(value)
        .strip()
        .casefold()
        .replace(" ", "")
    )

# ============================================
# ОПРЕДЕЛЕНИЕ ДНЯ НЕДЕЛИ
# ============================================

def get_weekday_value(product_rows, target_date: date):
    """
    Определяет значение дня недели
    в том же формате, который использовался
    в исторической таблице.

    Поддерживает:
    - числа от 0 до 6;
    - числа от 1 до 7;
    - русские и английские названия.
    """

    values = product_rows["ДеньНедели"]

    numeric = pd.to_numeric(
        values,
        errors="coerce"
    )

    valid = numeric.notna()

    # ----------------------------------------
    # ЕСЛИ ДЕНЬ НЕДЕЛИ УКАЗАН ЧИСЛОМ
    # ----------------------------------------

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

    # ----------------------------------------
    # ЕСЛИ ДЕНЬ НЕДЕЛИ УКАЗАН ТЕКСТОМ
    # ----------------------------------------

    target_weekday = target_date.weekday()

    for value in values.dropna().astype(str).unique():

        normalized = normalize_text(value)

        weekday_number = WEEKDAY_ALIASES.get(
            normalized
        )

        if weekday_number == target_weekday:

            return value

    return RUSSIAN_WEEKDAYS[target_weekday]

# ============================================
# ПОЛУЧЕНИЕ ПРОДАЖ ЗА КОНКРЕТНЫЙ ДЕНЬ
# ============================================

def get_previous_sales(history, target_day):
    """
    Получает продажи строго за указанную
    календарную дату.

    Если данных за этот день нет,
    возвращает NaN.

    Пропущенный день не заменяется
    ближайшей доступной записью.
    """

    if target_day in history:

        return float(
            history[target_day]
        )

    return np.nan

# ============================================
# СРЕДНИЕ ПРОДАЖИ ЗА 7 ДНЕЙ
# ============================================

def get_mean_sales_7_days(history, current_day):
    """
    Рассчитывает средние продажи за семь
    календарных дней до прогнозируемой даты.
    """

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

# ============================================
# ПРОГНОЗИРОВАНИЕ ОДНОГО ТОВАРА
# ============================================

def forecast_product(
    model,
    product_rows: pd.DataFrame,
    forecast_date: date
):
    """
    Выполняет прогноз продаж одного товара
    на указанную дату.

    Если прогнозируемая дата находится
    через несколько дней после последней
    исторической записи, выполняется


последовательное прогнозирование
    промежуточных дней.
    """

    # ----------------------------------------
    # 1. ПРОВЕРКА ИСТОРИЧЕСКИХ ДАННЫХ
    # ----------------------------------------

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

    # ----------------------------------------
    # 2. ФОРМИРОВАНИЕ ИСТОРИИ ПРОДАЖ
    # ----------------------------------------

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

    # ----------------------------------------
    # 3. ПОЛУЧЕНИЕ ПОСЛЕДНИХ ПРИЗНАКОВ ТОВАРА
    # ----------------------------------------

    template = product_rows.iloc[-1]

    # Начинаем со следующего дня
    current_day = (
        last_date + timedelta(days=1)
    )

    predicted_sales = None

    # ----------------------------------------
    # 4. ПОСЛЕДОВАТЕЛЬНОЕ ПРОГНОЗИРОВАНИЕ
    # ----------------------------------------

    while current_day <= forecast_date:

        # ------------------------------------
        # БАЗОВЫЕ ПРИЗНАКИ ТОВАРА
        # ------------------------------------

        row_features = {

            feature: template[feature]

            for feature in FEATURES

        }

        # ------------------------------------
        # ОБНОВЛЕНИЕ КАЛЕНДАРНЫХ ПРИЗНАКОВ
        # ------------------------------------

        row_features["ДеньНедели"] = (
            get_weekday_value(
                product_rows,
                current_day
            )
        )

        row_features["Месяц"] = (
            current_day.month
        )

        # ------------------------------------
        # РАСЧЁТ ЛАГОВЫХ ПРИЗНАКОВ
        # ------------------------------------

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

        # ------------------------------------
        # СРЕДНЕЕ ЗА 7 ДНЕЙ
        # ------------------------------------

        row_features["СреднееЗа7Дней"] = (
            get_mean_sales_7_days(
                history,
                current_day
            )
        )

        # ------------------------------------
        # ФОРМИРОВАНИЕ ДАННЫХ ДЛЯ МОДЕЛИ
        # ------------------------------------

        prediction_data = pd.DataFrame(
            [row_features],
            columns=FEATURES
        )

        # ------------------------------------
        # ВЫПОЛНЕНИЕ ПРОГНОЗА
        # ------------------------------------

        predicted_sales = float(
            model.predict(
                prediction_data
            )[0]
        )

        # ------------------------------------
        # ИСКЛЮЧАЕМ ОТРИЦАТЕЛЬНЫЕ ПРОДАЖИ
        # ------------------------------------

        predicted_sales = max(
            0.0,
            predicted_sales
        )

        #
        # ОБНОВЛЯЕМ ИСТОРИЮ
        # ------------------------------------

        history[current_day] = predicted_sales

        # Переходим к следующему дню
        current_day += timedelta(days=1)

    return predicted_sales