import numpy as np
import pandas as pd


def compute_eda_summary(df: pd.DataFrame) -> dict:
    """Return descriptive statistics and distribution info for the raw dataframe."""
    print("\n" + "=" * 30 + " 探索性数据分析 (EDA) " + "=" * 30)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    desc = df[numeric_cols].describe().T
    desc['skewness'] = df[numeric_cols].skew()
    desc['kurtosis'] = df[numeric_cols].kurtosis()
    desc['missing'] = df[numeric_cols].isnull().sum()

    print(f"📊 数据集形状: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"📅 时间跨度: {df.index.min().date()} ~ {df.index.max().date()}")
    print(f"📈 数值型特征数: {len(numeric_cols)}")
    print(f"🔍 缺失值总数: {df.isnull().sum().sum()}")

    corr_matrix = df[numeric_cols].corr()

    return {
        'shape': df.shape,
        'date_range': (str(df.index.min().date()), str(df.index.max().date())),
        'numeric_columns': numeric_cols,
        'describe': desc,
        'correlation_matrix': corr_matrix,
        'missing_total': int(df.isnull().sum().sum()),
    }
