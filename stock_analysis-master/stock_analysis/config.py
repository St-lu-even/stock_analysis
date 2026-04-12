from dataclasses import dataclass
import datetime as dt
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    stock_code: str
    stock_name: str
    start_date: str
    end_date: str


COLUMN_MAPPING = {
    '日期': 'Date',
    '开盘': 'Open',
    '收盘': 'Close',
    '最高': 'High',
    '最低': 'Low',
    '成交量': 'Volume',
    '成交额': 'Amount',
    '振幅': 'Amplitude',
    '涨跌幅': 'Change_Pct',
}

RAW_FEATURES = [
    'Open', 'High', 'Low', 'Close', 'Volume', 'Amount',
    'Amplitude', 'MA5', 'MA20', 'Volatility', 'RSI'
]

CLUSTER_FEATURES = ['Volatility', 'Change_Pct', 'Amplitude']

CLASSIFIER_PARAMS = {
    'n_estimators': 100,
    'max_depth': 4,
    'min_samples_leaf': 20,
    'random_state': 42,
}

RIDGE_ALPHA = 10.0
TIME_SERIES_SPLITS = 5
TRAIN_RATIO = 0.8
KMEANS_CLUSTERS = 3
KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 10
CORRELATION_THRESHOLD = 0.95
RESULTS_DIRNAME = 'results'
METRICS_FILENAME = 'metrics.json'
DASHBOARD_FILENAME = 'dashboard.png'
DATASET_SNAPSHOT_FILENAME = 'dataset_snapshot.csv'


def default_start_date() -> str:
    return (dt.datetime.now() - dt.timedelta(days=365 * 5)).strftime('%Y%m%d')


def default_end_date() -> str:
    return dt.datetime.now().strftime('%Y%m%d')


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent
