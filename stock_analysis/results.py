import json
from pathlib import Path

import pandas as pd

from .config import (
    ADVANCED_DASHBOARD_FILENAME,
    ABLATION_DASHBOARD_FILENAME,
    DASHBOARD_FILENAME,
    DATASET_SNAPSHOT_FILENAME,
    EDA_DASHBOARD_FILENAME,
    METRICS_FILENAME,
    RESULTS_DIRNAME,
    project_root,
)


def ensure_results_dir() -> Path:
    results_dir = project_root() / RESULTS_DIRNAME
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def build_result_paths() -> dict[str, Path]:
    results_dir = ensure_results_dir()
    return {
        'results_dir': results_dir,
        'metrics_path': results_dir / METRICS_FILENAME,
        'dashboard_path': results_dir / DASHBOARD_FILENAME,
        'eda_dashboard_path': results_dir / EDA_DASHBOARD_FILENAME,
        'advanced_dashboard_path': results_dir / ADVANCED_DASHBOARD_FILENAME,
        'ablation_dashboard_path': results_dir / ABLATION_DASHBOARD_FILENAME,
        'dataset_snapshot_path': results_dir / DATASET_SNAPSHOT_FILENAME,
    }


def save_metrics(metrics: dict, path: Path) -> None:
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')


def save_dataset_snapshot(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, encoding='utf-8-sig')
