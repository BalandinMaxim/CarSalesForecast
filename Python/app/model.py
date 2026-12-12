import numpy as np
from fastapi import HTTPException
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.config import (
    CATEGORICAL_FEATURES,
    MODEL_DISPLAY_NAMES,
    MODEL_PARAMETERS,
    NUMERIC_FEATURES,
    TARGET,
    TIME_SERIES_SPLITS,
    FEATURES,
)


def _create_preprocessor(model_key: str) -> ColumnTransformer:
    """Создаёт обработчик признаков; Gradient Boosting требует плотную матрицу."""
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=(model_key == "random_forest"),
                ),
            ),
        ]
    )
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
        ]
    )

def create_model(model_key: str = "random_forest") -> Pipeline:
    """Создаёт Pipeline с одним из поддерживаемых регрессоров."""
    if model_key not in MODEL_PARAMETERS:
        raise ValueError(f"Неизвестный тип модели: {model_key}")

    if model_key == "random_forest":
        estimator = RandomForestRegressor(**MODEL_PARAMETERS[model_key])
    elif model_key == "gradient_boosting":
        estimator = GradientBoostingRegressor(**MODEL_PARAMETERS[model_key])
    else:  # Защита на случай последующего расширения конфигурации.
        raise ValueError(f"Для модели {model_key} не задан алгоритм")

    return Pipeline(
        steps=[
            ("preprocessor", _create_preprocessor(model_key)),
            ("regressor", estimator),
        ]
    )

def _calculate_metrics(actual_values, predicted_values):
    """Рассчитывает MAE, R2 и MAPE. Нулевые y исключаются из MAPE."""
    actual = np.asarray(actual_values, dtype=float)
    predicted = np.asarray(predicted_values, dtype=float)

    mae = float(mean_absolute_error(actual, predicted))
    r2 = float(r2_score(actual, predicted)) if actual.size >= 2 else None

    non_zero_mask = np.abs(actual) > 1e-12
    mape_count = int(np.count_nonzero(non_zero_mask))
    if mape_count:
        mape = float(
            np.mean(
                np.abs(
                    (actual[non_zero_mask] - predicted[non_zero_mask])
                    / actual[non_zero_mask]
                )
            )
            * 100
        )
    else:
        # MAPE математически не определён, если все фактические значения равны нулю.
        mape = None

    return {
        "R2": round(r2, 4) if r2 is not None and np.isfinite(r2) else None,
        "MAE": round(mae, 4),
        "MAPE_percent": round(mape, 4) if mape is not None and np.isfinite(mape) else None,
        "MAPE_observations": mape_count,
        "observations": int(actual.size),
    }

def _evaluate_model(model_key: str, X, y, df):
    """Оценивает конкретную модель на одинаковых временных фолдах."""
    unique_dates = np.sort(df["Дата"].drop_duplicates().to_numpy())
    splitter = TimeSeriesSplit(n_splits=TIME_SERIES_SPLITS)

    actual_all = []
    predicted_all = []
    completed_folds = 0

    for train_indices, test_indices in splitter.split(unique_dates):
        train_dates = unique_dates[train_indices]
        test_dates = unique_dates[test_indices]
        train_mask = df["Дата"].isin(train_dates)
        test_mask = df["Дата"].isin(test_dates)

        X_train = X.loc[train_mask]
        y_train = y.loc[train_mask]
        X_test = X.loc[test_mask]
        y_test = y.loc[test_mask]

        if X_train.empty or X_test.empty:
            continue

        fold_model = create_model(model_key)
        fold_model.fit(X_train, y_train)
        predictions = fold_model.predict(X_test)

        actual_all.extend(y_test.to_numpy(dtype=float).tolist())
        predicted_all.extend(np.asarray(predictions, dtype=float).tolist())
        completed_folds += 1

    if completed_folds != TIME_SERIES_SPLITS or not actual_all:
        raise HTTPException(
            status_code=422,
            detail=f"Не удалось выполнить все временные разделения для {MODEL_DISPLAY_NAMES[model_key]}",
        )

    metrics = _calculate_metrics(actual_all, predicted_all)
    metrics["folds"] = completed_folds
    return metrics

def train_model(df):
    """
    Сравнивает Random Forest и Gradient Boosting на одинаковых временных
    разделениях, выбирает модель с минимальным MAPE и обучает её на всей таблице.

    Возвращает: итоговую модель, метрики выбранной модели, отображаемое имя.
    """
    X = df[FEATURES]
    y = df[TARGET]

    unique_dates = np.sort(df["Дата"].drop_duplicates().to_numpy())
    if len(unique_dates) < TIME_SERIES_SPLITS + 1:
        raise HTTPException(
            status_code=422,
            detail=(
                "Недостаточно исторических данных. Для TimeSeriesSplit "
                f"с {TIME_SERIES_SPLITS} разделениями необходимо не менее "
                f"{TIME_SERIES_SPLITS + 1} различных дат."
            ),
        )

    comparison = {}
    for model_key, display_name in MODEL_DISPLAY_NAMES.items():
        comparison[model_key] = _evaluate_model(model_key, X, y, df)

    # Основной критерий — минимальный MAPE. Если MAPE не определён для всех
    # моделей (в тестовых данных только нулевые продажи), используется MAE.
    candidates_with_mape = [
        key for key, value in comparison.items()
        if value["MAPE_percent"] is not None
    ]

    if candidates_with_mape:
        selected_key = min(
            candidates_with_mape,
            key=lambda key: (
                comparison[key]["MAPE_percent"],
                comparison[key]["MAE"],
            ),
        )
        selection_description = "Минимальный MAPE; при равенстве — минимальный MAE"
    else:
        selected_key = min(
            comparison,
            key=lambda key: comparison[key]["MAE"],
        )
        selection_description = "MAPE не определён (нулевые продажи); резервный критерий — минимальный MAE"

    final_model = create_model(selected_key)
    final_model.fit(X, y)

    selected_metrics = dict(comparison[selected_key])
    selected_metrics["criterion"] = selection_description
    selected_metrics["model_comparison"] = {
        MODEL_DISPLAY_NAMES[key]: comparison[key]
        for key in comparison
    }

    selected_name = MODEL_DISPLAY_NAMES[selected_key]
    return final_model, selected_metrics, selected_name