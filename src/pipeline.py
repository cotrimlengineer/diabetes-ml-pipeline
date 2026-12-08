import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.config import RANDOM_STATE, ZERO_AS_MISSING_COLS


def build_pipeline(feature_cols: list[str]) -> Pipeline:
    """Constrói o pipeline completo de pré-processamento e classificação."""
    remaining_cols = [c for c in feature_cols if c not in ZERO_AS_MISSING_COLS]

    zero_imputer = Pipeline(
        steps=[
            ("impute_zero", SimpleImputer(missing_values=0, strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    standard_prep = Pipeline(
        steps=[
            ("impute_nan", SimpleImputer(missing_values=np.nan, strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("biomedical_zeros", zero_imputer, ZERO_AS_MISSING_COLS),
            ("regular_numeric", standard_prep, remaining_cols),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )