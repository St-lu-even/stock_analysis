import subprocess
import sys

import pandas as pd

from .config import AppConfig, COLUMN_MAPPING


try:
    import akshare as ak
except ImportError:
    print("正在安装必要库...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "akshare"])
    import akshare as ak


def fetch_stock_data(config: AppConfig) -> pd.DataFrame:
    print(f"\n📡 正在同步 【{config.stock_name}】 数据并构建指标...")
    df = ak.stock_zh_a_hist(
        symbol=config.stock_code,
        period="daily",
        start_date=config.start_date,
        end_date=config.end_date,
        adjust="qfq",
    )
    df = df.rename(columns=COLUMN_MAPPING)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    return df.ffill().bfill()
