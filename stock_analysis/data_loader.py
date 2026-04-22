import subprocess
import sys
import time

import pandas as pd

from .config import AppConfig, COLUMN_MAPPING


try:
    import akshare as ak
except ImportError:
    print("正在安装必要库...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "akshare"])
    import akshare as ak


def _download_stock_hist(config: AppConfig) -> pd.DataFrame:
    return ak.stock_zh_a_hist(
        symbol=config.stock_code,
        period="daily",
        start_date=config.start_date,
        end_date=config.end_date,
        adjust="qfq",
    )


def fetch_stock_data(config: AppConfig) -> pd.DataFrame:
    print(f"\n📡 正在同步 【{config.stock_name}】 数据并构建指标...")

    max_retries = 3
    retry_delay_seconds = 3
    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            df = _download_stock_hist(config)
            df = df.rename(columns=COLUMN_MAPPING)
            if 'Date' not in df.columns:
                raise KeyError(f"缺少 Date 列，实际列名: {list(df.columns)}")
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            return df.ffill().bfill()
        except Exception as exc:
            last_error = exc
            print(f"⚠️ 第 {attempt}/{max_retries} 次拉取失败: {exc}")
            if attempt < max_retries:
                print(f"⏳ {retry_delay_seconds} 秒后重试...")
                time.sleep(retry_delay_seconds)

    raise RuntimeError(f"股票数据下载失败，已重试 {max_retries} 次，仍未成功。最后错误: {last_error}") from last_error
