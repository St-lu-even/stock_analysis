import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import CORRELATION_THRESHOLD, RAW_FEATURES, TRAIN_RATIO


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['MA5'] = df['Close'].rolling(5).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['Volatility'] = df['Close'].pct_change().rolling(20).std()
    df['RSI'] = (
        df['Close'].diff().where(df['Close'].diff() > 0, 0).rolling(14).mean()
        / df['Close'].diff().abs().rolling(14).mean()
    ) * 100
    future_3d_return = df['Close'].shift(-3) / df['Close'] - 1
    df['Target_Class'] = (future_3d_return > 0.01).astype(int)
    df['Target_Reg'] = df['Close'].shift(-1)
    return df.dropna().copy()


def select_features(df_clean: pd.DataFrame) -> tuple[list[str], list[str]]:
    corr_matrix = df_clean[RAW_FEATURES].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > CORRELATION_THRESHOLD)]
    final_features = [feature for feature in RAW_FEATURES if feature not in to_drop]
    return final_features, to_drop


def prepare_supervised_data(df_clean: pd.DataFrame, final_features: list[str]) -> dict:
    X_raw = df_clean[final_features].values
    y_cls = df_clean['Target_Class'].values
    y_reg = df_clean['Target_Reg'].values

    split_idx = int(len(X_raw) * TRAIN_RATIO)
    X_train_raw = X_raw[:split_idx]
    X_test_raw = X_raw[split_idx:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    X_all = np.vstack([X_train, X_test])

    return {
        'scaler': scaler,
        'X_all': X_all,
        'X_raw': X_raw,
        'y_cls': y_cls,
        'y_reg': y_reg,
        'split_idx': split_idx,
        'X_train_raw': X_train_raw,
        'X_test_raw': X_test_raw,
        'X_train': X_train,
        'X_test': X_test,
        'y_cls_train': y_cls[:split_idx],
        'y_cls_test': y_cls[split_idx:],
        'y_reg_train': y_reg[:split_idx],
        'y_reg_test': y_reg[split_idx:],
    }
