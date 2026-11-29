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

def create_model():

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

def train_model(df):

    X = df[FEATURES]

    y = df[TARGET]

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

    tscv = TimeSeriesSplit(


n_splits=TIME_SERIES_SPLITS
    )

    maes = []
    r2s = []
    mapes = []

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

        mae = mean_absolute_error(
            actual,
            predictions
        )

        maes.append(
            mae
        )

        if len(actual) >= 2:

            r2 = r2_score(
                actual,
                predictions
            )

            r2s.append(
                r2
            )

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

    if not maes or not mapes:

        raise HTTPException(
            status_code=422,
            detail="Не удалось выполнить оценку качества модели"
        )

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

    final_model = create_model()

    final_model.fit(
        X,
        y
    )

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