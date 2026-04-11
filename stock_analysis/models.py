import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_score, r2_score, recall_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler

from .config import (
    CLASSIFIER_PARAMS,
    CLUSTER_FEATURES,
    KMEANS_CLUSTERS,
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    RIDGE_ALPHA,
    TIME_SERIES_SPLITS,
)


def run_classification(supervised_data: dict) -> dict:
    print("\n" + "=" * 30 + " 分类预测 (防过拟合) " + "=" * 30)
    tscv = TimeSeriesSplit(n_splits=TIME_SERIES_SPLITS)

    baseline_clf = LogisticRegression(max_iter=1000, random_state=42)
    baseline_cv = cross_val_score(baseline_clf, supervised_data['X_train'], supervised_data['y_cls_train'], cv=tscv)
    baseline_clf.fit(supervised_data['X_train'], supervised_data['y_cls_train'])
    baseline_pred = baseline_clf.predict(supervised_data['X_test'])
    baseline_accuracy = accuracy_score(supervised_data['y_cls_test'], baseline_pred)

    clf = RandomForestClassifier(**CLASSIFIER_PARAMS)
    cv_results = cross_val_score(clf, supervised_data['X_train'], supervised_data['y_cls_train'], cv=tscv)
    clf.fit(supervised_data['X_train'], supervised_data['y_cls_train'])
    y_cls_pred = clf.predict(supervised_data['X_test'])

    accuracy = accuracy_score(supervised_data['y_cls_test'], y_cls_pred)
    precision = precision_score(supervised_data['y_cls_test'], y_cls_pred, zero_division=0)
    recall = recall_score(supervised_data['y_cls_test'], y_cls_pred, zero_division=0)
    f1 = f1_score(supervised_data['y_cls_test'], y_cls_pred, zero_division=0)

    print(f"📘 基线模型(LogisticRegression) 测试集准确率: {baseline_accuracy:.4f}")
    print(f"📈 滚动交叉验证平均准确率: {cv_results.mean():.4f}")
    print(f"📉 最终测试集准确率: {accuracy:.4f}")
    print(f"🎯 Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    return {
        'model': clf,
        'cv_results': cv_results,
        'y_pred': y_cls_pred,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'baseline': {
            'model_name': 'LogisticRegression',
            'cv_mean_accuracy': baseline_cv.mean(),
            'test_accuracy': baseline_accuracy,
        },
    }


def run_regression(supervised_data: dict) -> dict:
    print("\n" + "=" * 30 + " 回归预测 (正则化) " + "=" * 30)

    baseline_reg = LinearRegression()
    baseline_reg.fit(supervised_data['X_train'], supervised_data['y_reg_train'])
    baseline_pred = baseline_reg.predict(supervised_data['X_test'])
    baseline_r2 = r2_score(supervised_data['y_reg_test'], baseline_pred)
    baseline_mae = mean_absolute_error(supervised_data['y_reg_test'], baseline_pred)

    reg = Ridge(alpha=RIDGE_ALPHA)
    reg.fit(supervised_data['X_train'], supervised_data['y_reg_train'])
    y_reg_pred = reg.predict(supervised_data['X_test'])
    r2 = r2_score(supervised_data['y_reg_test'], y_reg_pred)
    mae = mean_absolute_error(supervised_data['y_reg_test'], y_reg_pred)

    print(f"📘 基线模型(LinearRegression) 测试集 R²: {baseline_r2:.4f} | MAE: {baseline_mae:.4f}")
    print(f"🏠 Ridge回归测试集 R²: {r2:.4f}")
    print(f"📏 Ridge回归测试集 MAE: {mae:.4f}")
    return {
        'model': reg,
        'y_pred': y_reg_pred,
        'r2': r2,
        'mae': mae,
        'baseline': {
            'model_name': 'LinearRegression',
            'test_r2': baseline_r2,
            'test_mae': baseline_mae,
        },
    }


def run_clustering(df_clean: pd.DataFrame) -> dict:
    print("\n" + "=" * 30 + " 聚类分析 (K-Means) " + "=" * 30)
    scaler = StandardScaler()
    cluster_data = scaler.fit_transform(df_clean[CLUSTER_FEATURES])

    kmeans = KMeans(
        n_clusters=KMEANS_CLUSTERS,
        random_state=KMEANS_RANDOM_STATE,
        n_init=KMEANS_N_INIT,
    )
    df_clustered = df_clean.copy()
    df_clustered['Cluster'] = kmeans.fit_predict(cluster_data)

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(cluster_data)
    df_clustered['PCA1'] = pca_data[:, 0]
    df_clustered['PCA2'] = pca_data[:, 1]

    print("✅ 聚类完成，已识别 3 种市场风格状态。")
    return {
        'cluster_features': CLUSTER_FEATURES,
        'cluster_data': cluster_data,
        'model': kmeans,
        'df_clustered': df_clustered,
    }
