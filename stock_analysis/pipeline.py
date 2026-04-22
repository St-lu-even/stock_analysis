from pathlib import Path

import pandas as pd

from .cli import prompt_data_source_choice, prompt_user_config
from .data_loader import fetch_stock_data
from .eda import compute_eda_summary
from .features import build_features, prepare_supervised_data, select_features
from .models import compute_learning_curves, run_ablation_study, run_classification, run_clustering, run_multi_regression, run_regression
from .results import build_result_paths, save_dataset_snapshot, save_metrics
from .visual_style import setup_chinese_font
from .visualization import plot_ablation_dashboard, plot_advanced_dashboard, plot_dashboard, plot_eda_dashboard


def run_pipeline() -> None:
    setup_chinese_font()
    config = prompt_user_config()
    result_paths = build_result_paths()
    data_source_choice = prompt_data_source_choice()

    if data_source_choice == '1':
        snapshot_path = result_paths['dataset_snapshot_path']
        if not snapshot_path.exists():
            raise FileNotFoundError(f"未找到已有数据快照: {snapshot_path}")
        print(f"\n📦 正在读取已有数据快照: {snapshot_path}")
        df = pd.read_csv(snapshot_path, index_col=0, parse_dates=True)
        if df.index.name != 'Date':
            df.index.name = 'Date'
    else:
        df = fetch_stock_data(config)

    eda_summary = compute_eda_summary(df)

    df_clean = build_features(df)
    save_dataset_snapshot(df_clean, result_paths['dataset_snapshot_path'])

    final_features, to_drop = select_features(df_clean)
    print(f"✅ 特征降维完成！剔除冗余: {to_drop}")
    print(f"✅ 保留核心特征: {final_features}")

    supervised_data = prepare_supervised_data(df_clean, final_features)
    classification_result = run_classification(supervised_data)
    regression_result = run_regression(supervised_data)
    multi_reg_result = run_multi_regression(supervised_data)
    ablation_result = run_ablation_study(supervised_data, final_features)
    clustering_result = run_clustering(df_clean)
    learning_curve_data = compute_learning_curves(supervised_data)

    metrics = {
        'stock_name': config.stock_name,
        'start_date': config.start_date,
        'end_date': config.end_date,
        'sample_count': int(len(df_clean)),
        'train_size': int(len(supervised_data['X_train'])),
        'test_size': int(len(supervised_data['X_test'])),
        'scaling_strategy': 'fit StandardScaler on training split only, then transform test split',
        'dropped_features': to_drop,
        'final_features': final_features,
        'eda': {
            'shape': list(eda_summary['shape']),
            'date_range': eda_summary['date_range'],
            'numeric_column_count': len(eda_summary['numeric_columns']),
            'missing_total': eda_summary['missing_total'],
        },
        'classification': {
            'best_params': classification_result['best_params'],
            'cv_mean_accuracy': float(classification_result['cv_results'].mean()),
            'test_accuracy': float(classification_result['accuracy']),
            'test_precision': float(classification_result['precision']),
            'test_recall': float(classification_result['recall']),
            'test_f1': float(classification_result['f1']),
            'test_roc_auc': float(classification_result['roc_auc']),
            'baseline': {
                'model_name': classification_result['baseline']['model_name'],
                'cv_mean_accuracy': float(classification_result['baseline']['cv_mean_accuracy']),
                'test_accuracy': float(classification_result['baseline']['test_accuracy']),
            },
        },
        'regression': {
            'model_name': 'LinearRegression',
            'test_r2': float(regression_result['r2']),
            'test_mae': float(regression_result['mae']),
            'test_rmse': float(regression_result['rmse']),
            'test_mape': float(regression_result['mape']),
            'baseline': {
                'model_name': regression_result['baseline']['model_name'],
                'cv_mean_r2': float(regression_result['baseline']['cv_mean_r2']),
                'test_r2': float(regression_result['baseline']['test_r2']),
                'test_mae': float(regression_result['baseline']['test_mae']),
                'test_rmse': float(regression_result['baseline']['test_rmse']),
            },
        },
        'multi_regression': {
            name: {k: float(v) for k, v in vals.items()}
            for name, vals in multi_reg_result['results'].items()
        },
        'ablation': ablation_result['results'],
        'clustering': {
            'cluster_features': clustering_result['cluster_features'],
            'cluster_count': int(clustering_result['model'].n_clusters),
            'silhouette_score': float(clustering_result['silhouette_score']),
            'calinski_harabasz_score': float(clustering_result['calinski_harabasz_score']),
            'pca_explained_variance_ratio': clustering_result['pca_explained_variance_ratio'],
            'elbow_silhouette_scores': [float(s) for s in clustering_result['elbow']['silhouette_scores']],
            'elbow_calinski_scores': [float(s) for s in clustering_result['elbow']['calinski_scores']],
        },
        'learning_curve': learning_curve_data,
        'artifacts': {
            'metrics_file': str(result_paths['metrics_path']),
            'dashboard_file': str(result_paths['dashboard_path']),
            'eda_dashboard_file': str(result_paths['eda_dashboard_path']),
            'advanced_dashboard_file': str(result_paths['advanced_dashboard_path']),
            'dataset_snapshot_file': str(result_paths['dataset_snapshot_path']),
        },
    }
    save_metrics(metrics, result_paths['metrics_path'])

    plot_eda_dashboard(
        stock_name=config.stock_name,
        df=df_clean,
        eda_summary=eda_summary,
        save_path=result_paths['eda_dashboard_path'],
    )

    plot_dashboard(
        stock_name=config.stock_name,
        df_clustered=clustering_result['df_clustered'],
        split_idx=supervised_data['split_idx'],
        y_reg_test=supervised_data['y_reg_test'],
        y_reg_pred=regression_result['y_pred'],
        classifier_model=classification_result['model'],
        final_features=final_features,
        y_cls_test=supervised_data['y_cls_test'],
        y_cls_pred=classification_result['y_pred'],
        cluster_features=clustering_result['cluster_features'],
        save_path=result_paths['dashboard_path'],
    )

    plot_advanced_dashboard(
        stock_name=config.stock_name,
        y_cls_test=supervised_data['y_cls_test'],
        y_cls_proba=classification_result['y_proba'],
        learning_curve_data=learning_curve_data,
        clustering_result=clustering_result,
        multi_reg_result=multi_reg_result,
        _supervised_data=supervised_data,
        save_path=result_paths['advanced_dashboard_path'],
    )

    plot_ablation_dashboard(
        ablation_result=ablation_result,
        save_path=result_paths['ablation_dashboard_path'],
    )

    print(f"\n📁 指标已保存: {result_paths['metrics_path']}")
    print(f"🖼️ EDA图表已保存: {result_paths['eda_dashboard_path']}")
    print(f"🖼️ 主图表已保存: {result_paths['dashboard_path']}")
    print(f"🖼️ 高级分析图表已保存: {result_paths['advanced_dashboard_path']}")
    print(f"🖼️ 消融实验图表已保存: {result_paths['ablation_dashboard_path']}")
    print(f"🗂️ 数据快照已保存: {result_paths['dataset_snapshot_path']}")
    print("\n✅ 全流程分析已执行完毕。")
