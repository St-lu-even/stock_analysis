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
    'Amplitude', 'Change_Pct', 'MA5', 'MA20', 'Volatility', 'RSI'
]

EDA_FEATURES = [
    'Open', 'High', 'Low', 'Close', 'Volume', 'Amount',
    'Amplitude', 'Change_Pct', 'MA5', 'MA20', 'Volatility', 'RSI'
]

DISPLAY_NAME_MAP = {
    'Open': '开盘价',
    'High': '最高价',
    'Low': '最低价',
    'Close': '收盘价',
    'Volume': '成交量',
    'Amount': '成交额',
    'Amplitude': '振幅',
    'Change_Pct': '涨跌幅',
    'MA5': '5日均线',
    'MA20': '20日均线',
    'Volatility': '波动率',
    'RSI': 'RSI',
}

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

ELBOW_K_RANGE = range(2, 11)

RF_PARAM_GRID = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 4, 5, 6],
    'min_samples_leaf': [10, 20, 30],
}

RIDGE_PARAM_GRID = {
    'alpha': [0.1, 1.0, 5.0, 10.0, 50.0, 100.0],
}

REGRESSION_MODELS = {
    'LinearRegression': {},
    'Ridge': {'alpha': 10.0},
    'RandomForestRegressor': {'n_estimators': 100, 'max_depth': 5, 'random_state': 42},
    'GradientBoostingRegressor': {'n_estimators': 100, 'max_depth': 3, 'random_state': 42},
}

LEARNING_CURVE_SPLITS = 5
LEARNING_CURVE_TRAIN_SIZES = [0.2, 0.4, 0.6, 0.8, 1.0]
RESULTS_DIRNAME = 'results'
METRICS_FILENAME = 'metrics.json'
DASHBOARD_FILENAME = 'dashboard.png'
EDA_DASHBOARD_FILENAME = 'eda_dashboard.png'
ADVANCED_DASHBOARD_FILENAME = 'advanced_dashboard.png'
ABLATION_DASHBOARD_FILENAME = 'ablation_dashboard.png'
DATASET_SNAPSHOT_FILENAME = 'dataset_snapshot.csv'


def default_start_date() -> str:
    return (dt.datetime.now() - dt.timedelta(days=365 * 5)).strftime('%Y%m%d')


def default_end_date() -> str:
    return dt.datetime.now().strftime('%Y%m%d')


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent
