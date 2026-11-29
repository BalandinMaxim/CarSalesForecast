import numpy as np

from fastapi import HTTPException

from sklearn.compose import ColumnTransformer

from sklearn.ensemble import RandomForestRegressor

from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)

from sklearn.model_selection import TimeSeriesSplit

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder

from app.config import (
    FEATURES,
    TARGET,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    MODEL_PARAMETERS,
    TIME_SERIES_SPLITS
)

# ============================================
# СОЗДАНИЕ МОДЕЛИ RANDOM FOREST
# ============================================

def create_model():
    """
    Создаёт модель Random Forest.

    Дополнительно выполняет предварительную
    обработку категориальных и числовых признаков.
    """

    # ----------------------------------------
    # 1. ОБРАБОТКА КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ
    # ----------------------------------------

    categorical_transformer = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )

        ]
    )

    # ----------------------------------------
    # 2. ОБРАБОТКА ЧИСЛОВЫХ ПРИЗНАКОВ
    # ----------------------------------------

    numeric_transformer = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            )

        ]
    )

    # ----------------------------------------
    # 3. ОБЪЕДИНЕНИЕ ОБРАБОТЧИКОВ
    # ----------------------------------------

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            ),

            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            )

        ]

    )

    # ----------------------------------------
    # 4. СОЗДАНИЕ RANDOM FOREST
    # ----------------------------------------

    model = Pipeline(

        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "random_forest",
                RandomForestRegressor(
                    **MODEL_PARAMETERS
                )
            )

        ]

    )

    return model

# ============================================
# ОБУЧЕНИЕ И ОЦЕНКА МОДЕЛИ
# ============================================

def train_model(df):
    """
    Обучает модель Random Forest.

    Выполняет:

    1. Разделение данных на обучающие и тестовые выборки.
    2. Обучение модели на временных разделениях.
    3. Расчёт MAE, R2 и MAPE.
    4. Итоговое обучение модели на всей таблице.

    Возвращает:
    final_model - обученная модель.
    metrics - показатели качества модели.
    """

    # ----------------------------------------
    # 1. ФОРМИРОВАНИЕ ПРИЗНАКОВ И ЦЕЛИ
    # ----------------------------------------

    X = df[FEATURES]

    y = df[TARGET]

    # ----------------------------------------
    # 2. ПОЛУЧЕНИЕ УНИКАЛЬНЫХ ДАТ
    # ----------------------------------------

    unique_dates = np.sort(
        df["Дата"]
        .drop_duplicates()
        .to_numpy()
    )

    # Для пяти временных разделений нужно
    # не менее двух дат в каждом тестовом блоке.
    if len(unique_dates) < 12:

        raise HTTPException(
            status_code=422,
            detail=(
                "Недостаточно исторических данных. "
                "Для TimeSeriesSplit с 5 разделениями "
                "необходимо не менее 12 различных дат."
            )
        )

    # ----------------------------------------
    # 3. СОЗДАНИЕ ВРЕМЕННЫХ РАЗДЕЛЕНИЙ
    # ----------------------------------------

    tscv = TimeSeriesSplit(


n_splits=TIME_SERIES_SPLITS
    )

    maes = []
    r2s = []
    mapes = []

    # ----------------------------------------
    # 4. ПРОВЕРКА КАЧЕСТВА НА РАЗДЕЛЕНИЯХ
    # ----------------------------------------

    for train_indices, test_indices in tscv.split(unique_dates):

        train_dates = unique_dates[train_indices]

        test_dates = unique_dates[test_indices]

        # Разделяем строки по датам
        train_mask = df["Дата"].isin(
            train_dates
        )

        test_mask = df["Дата"].isin(
            test_dates
        )

        X_train = X.loc[train_mask]

        y_train = y.loc[train_mask]

        X_test = X.loc[test_mask]

        y_test = y.loc[test_mask]

        if X_train.empty or X_test.empty:

            continue

        # Создаём отдельную модель для разделения
        fold_model = create_model()

        # Обучаем модель
        fold_model.fit(
            X_train,
            y_train
        )

        # Получаем прогнозы
        predictions = fold_model.predict(
            X_test
        )

        actual = y_test.to_numpy()

        # ------------------------------------
        # MAE
        # ------------------------------------

        mae = mean_absolute_error(
            actual,
            predictions
        )

        maes.append(
            mae
        )

        # ------------------------------------
        # R2
        # ------------------------------------

        if len(actual) >= 2:

            r2 = r2_score(
                actual,
                predictions
            )

            r2s.append(
                r2
            )

        # ------------------------------------
        # MAPE
        # ------------------------------------

        denominator = np.where(
            actual == 0,
            1,
            np.abs(actual)
        )

        mape = np.mean(
            np.abs(
                (actual - predictions) / denominator
            )
        ) * 100

        mapes.append(
            mape
        )

    # ----------------------------------------
    # 5. ПРОВЕРКА РЕЗУЛЬТАТОВ
    # ----------------------------------------

    if not maes or not mapes:

        raise HTTPException(
            status_code=422,
            detail="Не удалось выполнить оценку качества модели"
        )

    # ----------------------------------------
    # 6. РАСЧЁТ СРЕДНИХ МЕТРИК
    # ----------------------------------------

    mean_mae = float(
        np.mean(maes)
    )

    mean_r2 = (
        float(np.mean(r2s))
        if r2s
        else None
    )

    mean_mape = float(
        np.mean(mapes)
    )

    # ----------------------------------------
    # 7. ИТОГОВОЕ ОБУЧЕНИЕ НА ВСЕХ ДАННЫХ
    # ----------------------------------------

    final_model = create_model()

    final_model.fit(
        X,
        y
    )

    # ----------------------------------------
    # 8. ФОРМИРОВАНИЕ МЕТРИК
    # ----------------------------------------

    metrics = {

        "R2": (
            round(mean_r2, 4)
            if mean_r2 is not None
            else None
        ),

        "MAE": round(
            mean_mae,
            4
        ),

        "MAPE_percent": round(
            mean_mape,
            4
        ),

        "folds": TIME_SERIES_SPLITS

    }

    return final_model, metrics