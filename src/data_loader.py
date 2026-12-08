from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import COLUMN_NAMES, DATA_URL, RANDOM_STATE, TARGET_COL, TEST_SIZE


def load_dataset(url: str = DATA_URL) -> pd.DataFrame:
    """Carrega o dataset bruto atribuindo os cabeçalhos."""
    return pd.read_csv(url, names=COLUMN_NAMES)


def split_features_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separa X e y e executa split estratificado para manter a proporção das classes."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )