import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler

from .config import (
    CLASSIFIER_PARAMS,
    CLUSTER_FEATURES,
    ELBOW_K_RANGE,
    KMEANS_CLUSTERS,
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    LEARNING_CURVE_SPLITS,
    LEARNING_CURVE_TRAIN_SIZES,
    REGRESSION_MODELS,
    RF_PARAM_GRID,
    RIDGE_ALPHA,
    RIDGE_PARAM_GRID,
    TIME_SERIES_SPLITS,
)

_MODEL_CLASS_MAP = {
    'LinearRegression': LinearRegression,
    'Ridge': Ridge,
    'RandomForestRegressor': RandomForestRegressor,
    'GradientBoostingRegressor': GradientBoostingRegressor,
}


def run_classification(supervised_data: dict) -> dict:
    print("\n" + "=" * 30 + " 分类预测 (GridSearchCV 调参) " + "=" * 30)
    tscv = TimeSeriesSplit(n_splits=TIME_SERIES_SPLITS)

    baseline_clf = LogisticRegression(max_iter=1000, random_state=42)
    baseline_cv = cross_val_score(baseline_clf, supervised_data['X_train'], supervised_data['y_cls_train'], cv=tscv)
    baseline_clf.fit(supervised_data['X_train'], supervised_data['y_cls_train'])
    baseline_pred = baseline_clf.predict(supervised_data['X_test'])
    baseline_accuracy = accuracy_score(supervised_data['y_cls_test'], baseline_pred)

    print("🔧 正在进行随机森林超参数搜索 (GridSearchCV)...")
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        RF_PARAM_GRID,
        cv=tscv,
        scoring='accuracy',
        n_jobs=-1,
    )
    grid_search.fit(supervised_data['X_train'], supervised_data['y_cls_train'])
    best_params = grid_search.best_params_
    print(f"✅ 最优参数: {best_params}")

    clf = grid_search.best_estimator_
    cv_results = cross_val_score(clf, supervised_data['X_train'], supervised_data['y_cls_train'], cv=tscv)
    y_cls_pred = clf.predict(supervised_data['X_test'])
    y_cls_proba = clf.predict_proba(supervised_data['X_test'])[:, 1]

    accuracy = accuracy_score(supervised_data['y_cls_test'], y_cls_pred)
    precision = precision_score(supervised_data['y_cls_test'], y_cls_pred, zero_division=0)
    recall = recall_score(supervised_data['y_cls_test'], y_cls_pred, zero_division=0)
    f1 = f1_score(supervised_data['y_cls_test'], y_cls_pred, zero_division=0)
    roc_auc = roc_auc_score(supervised_data['y_cls_test'], y_cls_proba)

    print(f"📘 基线模型(LogisticRegression) 测试集准确率: {baseline_accuracy:.4f}")
    print(f"📈 滚动交叉验证平均准确率: {cv_results.mean():.4f}")
    print(f"📉 最终测试集准确率: {accuracy:.4f}")
    print(f"🎯 Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    print(f"📊 ROC-AUC: {roc_auc:.4f}")
    return {
        'model': clf,
        'cv_results': cv_results,
        'y_pred': y_cls_pred,
        'y_proba': y_cls_proba,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'best_params': best_params,
        'baseline': {
            'model_name': 'LogisticRegression',
            'cv_mean_accuracy': baseline_cv.mean(),
            'test_accuracy': baseline_accuracy,
        },
    }


def run_regression(supervised_data: dict) -> dict:
    print("\n" + "=" * 30 + " 回归预测 (LinearRegression 主模型) " + "=" * 30)

    tscv = TimeSeriesSplit(n_splits=TIME_SERIES_SPLITS)
    baseline_reg = Ridge()
    baseline_cv = cross_val_score(baseline_reg, supervised_data['X_train'], supervised_data['y_reg_train'], cv=tscv, scoring='r2')
    baseline_reg.fit(supervised_data['X_train'], supervised_data['y_reg_train'])
    baseline_pred = baseline_reg.predict(supervised_data['X_test'])
    baseline_r2 = r2_score(supervised_data['y_reg_test'], baseline_pred)
    baseline_mae = mean_absolute_error(supervised_data['y_reg_test'], baseline_pred)
    baseline_rmse = np.sqrt(mean_squared_error(supervised_data['y_reg_test'], baseline_pred))

    reg = LinearRegression()
    reg.fit(supervised_data['X_train'], supervised_data['y_reg_train'])
    y_reg_pred = reg.predict(supervised_data['X_test'])
    r2 = r2_score(supervised_data['y_reg_test'], y_reg_pred)
    mae = mean_absolute_error(supervised_data['y_reg_test'], y_reg_pred)
    rmse = np.sqrt(mean_squared_error(supervised_data['y_reg_test'], y_reg_pred))
    y_nonzero = supervised_data['y_reg_test'][supervised_data['y_reg_test'] != 0]
    pred_nonzero = y_reg_pred[supervised_data['y_reg_test'] != 0]
    mape = np.mean(np.abs((y_nonzero - pred_nonzero) / y_nonzero)) * 100

    print(f"📘 基线模型(Ridge) CV均值: {baseline_cv.mean():.4f}")
    print(f"📘 基线模型(Ridge) R²: {baseline_r2:.4f} | MAE: {baseline_mae:.4f} | RMSE: {baseline_rmse:.4f}")
    print(f"🏠 主模型(LinearRegression) R²: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | MAPE: {mape:.2f}%")
    return {
        'model': reg,
        'y_pred': y_reg_pred,
        'r2': r2,
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'best_alpha': None,
        'baseline': {
            'model_name': 'Ridge',
            'cv_mean_r2': baseline_cv.mean(),
            'test_r2': baseline_r2,
            'test_mae': baseline_mae,
            'test_rmse': baseline_rmse,
        },
    }


def run_multi_regression(supervised_data: dict) -> dict:
    """Train multiple regression models for horizontal comparison."""
    print("\n" + "=" * 30 + " 多模型回归横向对比 " + "=" * 30)
    results = {}
    predictions = {}

    for name, params in REGRESSION_MODELS.items():
        model_cls = _MODEL_CLASS_MAP[name]
        model = model_cls(**params)
        model.fit(supervised_data['X_train'], supervised_data['y_reg_train'])
        y_pred = model.predict(supervised_data['X_test'])
        predictions[name] = y_pred

        r2 = r2_score(supervised_data['y_reg_test'], y_pred)
        mae = mean_absolute_error(supervised_data['y_reg_test'], y_pred)
        rmse = np.sqrt(mean_squared_error(supervised_data['y_reg_test'], y_pred))

        results[name] = {'r2': r2, 'mae': mae, 'rmse': rmse}
        print(f"  ✅ {name:<30s} R²: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f}")

    return {'results': results, 'predictions': predictions}


def run_ablation_study(supervised_data: dict, final_features: list[str]) -> dict:
    """Run a lightweight ablation study for report-ready comparison."""
    print("\n" + "=" * 30 + " 消融实验 (Ablation Study) " + "=" * 30)
    tscv = TimeSeriesSplit(n_splits=TIME_SERIES_SPLITS)

    ablations = {
        'full_features': final_features,
        'drop_technical_indicators': [f for f in final_features if f not in {'MA5', 'MA20', 'Volatility', 'RSI'}],
        'drop_volume_amount': [f for f in final_features if f not in {'Volume', 'Amount'}],
    }

    results = {}
    for name, features in ablations.items():
        if not features:
            continue

        X_train = supervised_data['X_train_raw'][:, [final_features.index(f) for f in features]]
        X_test = supervised_data['X_test_raw'][:, [final_features.index(f) for f in features]]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = RandomForestClassifier(**CLASSIFIER_PARAMS)
        clf.fit(X_train_scaled, supervised_data['y_cls_train'])
        y_pred = clf.predict(X_test_scaled)
        y_proba = clf.predict_proba(X_test_scaled)[:, 1]

        accuracy = accuracy_score(supervised_data['y_cls_test'], y_pred)
        precision = precision_score(supervised_data['y_cls_test'], y_pred, zero_division=0)
        recall = recall_score(supervised_data['y_cls_test'], y_pred, zero_division=0)
        f1 = f1_score(supervised_data['y_cls_test'], y_pred, zero_division=0)
        roc_auc = roc_auc_score(supervised_data['y_cls_test'], y_proba)

        cv_scores = cross_val_score(clf, X_train_scaled, supervised_data['y_cls_train'], cv=tscv)
        results[name] = {
            'features': features,
            'cv_mean_accuracy': float(cv_scores.mean()),
            'test_accuracy': float(accuracy),
            'test_precision': float(precision),
            'test_recall': float(recall),
            'test_f1': float(f1),
            'test_roc_auc': float(roc_auc),
        }
        print(f"  ✅ {name:<28s} Acc: {accuracy:.4f} | F1: {f1:.4f} | AUC: {roc_auc:.4f}")

    return {'results': results}


def run_clustering(df_clean: pd.DataFrame) -> dict:
    print("\n" + "=" * 30 + " 聚类分析 (K-Means + Elbow) " + "=" * 30)
    scaler = StandardScaler()
    cluster_data = scaler.fit_transform(df_clean[CLUSTER_FEATURES])

    inertias = []
    silhouette_scores = []
    calinski_scores = []
    for k in ELBOW_K_RANGE:
        km = KMeans(n_clusters=k, random_state=KMEANS_RANDOM_STATE, n_init=KMEANS_N_INIT)
        labels = km.fit_predict(cluster_data)
        inertias.append(km.inertia_)
        silhouette_scores.append(silhouette_score(cluster_data, labels))
        calinski_scores.append(calinski_harabasz_score(cluster_data, labels))
    print(f"📊 Elbow Method 完成 (K={ELBOW_K_RANGE.start}~{ELBOW_K_RANGE.stop - 1})")

    kmeans = KMeans(
        n_clusters=KMEANS_CLUSTERS,
        random_state=KMEANS_RANDOM_STATE,
        n_init=KMEANS_N_INIT,
    )
    df_clustered = df_clean.copy()
    final_labels = kmeans.fit_predict(cluster_data)
    df_clustered['Cluster'] = final_labels

    sil = silhouette_score(cluster_data, final_labels)
    cal = calinski_harabasz_score(cluster_data, final_labels)

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(cluster_data)
    df_clustered['PCA1'] = pca_data[:, 0]
    df_clustered['PCA2'] = pca_data[:, 1]

    print(f"✅ 聚类完成 (K={KMEANS_CLUSTERS}) | Silhouette: {sil:.4f} | Calinski-Harabasz: {cal:.2f}")
    return {
        'cluster_features': CLUSTER_FEATURES,
        'cluster_data': cluster_data,
        'model': kmeans,
        'df_clustered': df_clustered,
        'elbow': {
            'k_range': list(ELBOW_K_RANGE),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'calinski_scores': calinski_scores,
        },
        'silhouette_score': sil,
        'calinski_harabasz_score': cal,
        'pca_explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
    }


def compute_learning_curves(supervised_data: dict) -> dict:
    """Compute learning curves for the classification model."""
    print("\n" + "=" * 30 + " 学习曲线计算 " + "=" * 30)
    tscv = TimeSeriesSplit(n_splits=LEARNING_CURVE_SPLITS)
    clf = RandomForestClassifier(**CLASSIFIER_PARAMS)

    train_sizes_abs, train_scores, val_scores = learning_curve(
        clf,
        supervised_data['X_train'],
        supervised_data['y_cls_train'],
        train_sizes=LEARNING_CURVE_TRAIN_SIZES,
        cv=tscv,
        scoring='accuracy',
        n_jobs=-1,
    )
    print("✅ 学习曲线计算完成")
    return {
        'train_sizes': train_sizes_abs.tolist(),
        'train_scores_mean': train_scores.mean(axis=1).tolist(),
        'train_scores_std': train_scores.std(axis=1).tolist(),
        'val_scores_mean': val_scores.mean(axis=1).tolist(),
        'val_scores_std': val_scores.std(axis=1).tolist(),
    }
