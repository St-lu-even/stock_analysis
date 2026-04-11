from .cli import prompt_user_config
from .data_loader import fetch_stock_data
from .features import build_features, prepare_supervised_data, select_features
from .models import run_classification, run_clustering, run_regression
from .results import build_result_paths, save_dataset_snapshot, save_metrics
from .visual_style import setup_chinese_font
from .visualization import plot_dashboard


def run_pipeline() -> None:
    setup_chinese_font()
    config = prompt_user_config()
    result_paths = build_result_paths()

    df = fetch_stock_data(config)
    df_clean = build_features(df)
    save_dataset_snapshot(df_clean, result_paths['dataset_snapshot_path'])

    final_features, to_drop = select_features(df_clean)
    print(f"✅ 特征降维完成！剔除冗余: {to_drop}")
    print(f"✅ 保留核心特征: {final_features}")

    supervised_data = prepare_supervised_data(df_clean, final_features)
    classification_result = run_classification(supervised_data)
    regression_result = run_regression(supervised_data)
    clustering_result = run_clustering(df_clean)

    metrics = {
        'stock_code': config.stock_code,
        'stock_name': config.stock_name,
        'start_date': config.start_date,
        'end_date': config.end_date,
        'sample_count': int(len(df_clean)),
        'train_size': int(len(supervised_data['X_train'])),
        'test_size': int(len(supervised_data['X_test'])),
        'scaling_strategy': 'fit StandardScaler on training split only, then transform test split',
        'dropped_features': to_drop,
        'final_features': final_features,
        'classification': {
            'cv_mean_accuracy': float(classification_result['cv_results'].mean()),
            'test_accuracy': float(classification_result['accuracy']),
            'test_precision': float(classification_result['precision']),
            'test_recall': float(classification_result['recall']),
            'test_f1': float(classification_result['f1']),
            'baseline': {
                'model_name': classification_result['baseline']['model_name'],
                'cv_mean_accuracy': float(classification_result['baseline']['cv_mean_accuracy']),
                'test_accuracy': float(classification_result['baseline']['test_accuracy']),
            },
        },
        'regression': {
            'test_r2': float(regression_result['r2']),
            'test_mae': float(regression_result['mae']),
            'baseline': {
                'model_name': regression_result['baseline']['model_name'],
                'test_r2': float(regression_result['baseline']['test_r2']),
                'test_mae': float(regression_result['baseline']['test_mae']),
            },
        },
        'clustering': {
            'cluster_features': clustering_result['cluster_features'],
            'cluster_count': int(clustering_result['model'].n_clusters),
        },
        'artifacts': {
            'metrics_file': str(result_paths['metrics_path']),
            'dashboard_file': str(result_paths['dashboard_path']),
            'dataset_snapshot_file': str(result_paths['dataset_snapshot_path']),
        },
    }
    save_metrics(metrics, result_paths['metrics_path'])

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

    print(f"📁 指标已保存: {result_paths['metrics_path']}")
    print(f"🖼️ 图表已保存: {result_paths['dashboard_path']}")
    print(f"🗂️ 数据快照已保存: {result_paths['dataset_snapshot_path']}")
    print("\n✅ 全流程分析已执行完毕。")
