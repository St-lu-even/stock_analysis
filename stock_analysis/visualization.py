import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_curve

from .config import DISPLAY_NAME_MAP, EDA_FEATURES


_CLUSTER_STAGE_LABELS = ['偏弱阶段', '震荡阶段', '偏强阶段']


def _assign_cluster_stage_names(cluster_summary: pd.DataFrame) -> dict[int, str]:
    """Assign readable stage names by average return intensity."""
    if 'Change_Pct' not in cluster_summary.columns:
        return {int(idx): f'阶段 {idx}' for idx in cluster_summary.index}

    ordered = cluster_summary['Change_Pct'].sort_values().index.tolist()
    labels = {}
    for pos, idx in enumerate(ordered):
        labels[int(idx)] = _CLUSTER_STAGE_LABELS[min(pos, len(_CLUSTER_STAGE_LABELS) - 1)]
    for i, idx in enumerate(cluster_summary.index):
        labels.setdefault(int(idx), f'阶段 {i + 1}')
    return labels


def plot_eda_dashboard(
    stock_name: str,
    df: pd.DataFrame,
    eda_summary: dict,
    save_path: Path | None = None,
) -> None:
    """Generate separate EDA figures to avoid overcrowded layouts."""
    numeric_cols = eda_summary['numeric_columns']
    plot_cols = [c for c in EDA_FEATURES if c in numeric_cols][:8]

    base_path = None
    if save_path is not None:
        base_path = save_path.with_suffix('')

    fig1, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig1.suptitle(f"{stock_name} EDA - 数值特征分布", fontsize=16, fontweight='bold', y=0.98)
    for i, col in enumerate(plot_cols):
        ax = axes[i // 4, i % 4]
        ax.hist(df[col].dropna(), bins=30, color='steelblue', alpha=0.7, edgecolor='white')
        ax.set_title(DISPLAY_NAME_MAP.get(col, col), fontsize=9)
        ax.tick_params(labelsize=7)
    for i in range(len(plot_cols), 8):
        axes[i // 4, i % 4].axis('off')
    fig1.tight_layout(rect=[0, 0.03, 1, 0.95])
    if base_path is not None:
        fig1.savefig(base_path.parent / f"{base_path.name}_dist.png", dpi=300, bbox_inches='tight')

    fig2, (ax_box, ax_ts) = plt.subplots(1, 2, figsize=(16, 6))
    fig2.suptitle(f"{stock_name} EDA - 特征箱线图与价格走势", fontsize=16, fontweight='bold', y=0.98)
    box_cols = [c for c in ['Close', 'Volume', 'Amplitude', 'Volatility', 'RSI'] if c in df.columns]
    if box_cols:
        from sklearn.preprocessing import StandardScaler
        box_data = pd.DataFrame(StandardScaler().fit_transform(df[box_cols].dropna()), columns=box_cols)
        box_data.boxplot(ax=ax_box, grid=False)
        ax_box.set_title("特征分布箱线图（标准化后）", fontsize=10)
        ax_box.tick_params(axis='x', rotation=20, labelsize=8)
        ax_box.set_xticklabels([DISPLAY_NAME_MAP.get(c, c) for c in box_cols])
    if 'Close' in df.columns:
        ax_ts.plot(df.index, df['Close'], color='#1f77b4', linewidth=1.0, label='Close')
        if 'MA5' in df.columns:
            ax_ts.plot(df.index, df['MA5'], color='orange', linewidth=0.8, alpha=0.8, label='5日均线')
        if 'MA20' in df.columns:
            ax_ts.plot(df.index, df['MA20'], color='green', linewidth=0.8, alpha=0.8, label='20日均线')
        ax_ts.set_title("收盘价与均线走势", fontsize=10)
        ax_ts.legend(fontsize=8)
    fig2.tight_layout(rect=[0, 0.03, 1, 0.95])
    if base_path is not None:
        fig2.savefig(base_path.parent / f"{base_path.name}_box_ts.png", dpi=300, bbox_inches='tight')

    fig3, ax_corr = plt.subplots(figsize=(12, 10), constrained_layout=True)
    fig3.suptitle(f"{stock_name} EDA - 特征相关性矩阵", fontsize=16, fontweight='bold')
    corr = eda_summary['correlation_matrix']
    display_cols = [c for c in EDA_FEATURES if c in corr.columns]
    mask = np.triu(np.ones_like(corr.loc[display_cols, display_cols], dtype=bool))
    corr_display = corr.loc[display_cols, display_cols].rename(index=DISPLAY_NAME_MAP, columns=DISPLAY_NAME_MAP)
    sns.heatmap(
        corr_display,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        ax=ax_corr,
        annot_kws={'size': 7},
        square=True,
    )
    ax_corr.tick_params(labelsize=7)
    if base_path is not None:
        fig3.savefig(base_path.parent / f"{base_path.name}_corr.png", dpi=300, bbox_inches='tight')

    plt.show()


def plot_dashboard(
    stock_name: str,
    df_clustered: pd.DataFrame,
    split_idx: int,
    y_reg_test,
    y_reg_pred,
    classifier_model,
    final_features: list[str],
    y_cls_test,
    y_cls_pred,
    cluster_features: list[str],
    save_path: Path | None = None,
) -> None:
    """Original main dashboard with 5 panels."""
    fig = plt.figure(constrained_layout=True)
    fig.suptitle(f"{stock_name} 机器学习多任务分析总览", fontsize=16, fontweight='bold')
    gs = fig.add_gridspec(3, 2)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df_clustered.index[split_idx:], y_reg_test, label='实际价格', color='black', alpha=0.6)
    ax1.plot(df_clustered.index[split_idx:], y_reg_pred, label='预测趋势', color='red', linestyle='--')
    ax1.set_title(f"{stock_name} 价格回归预测（测试集）")
    ax1.legend()

    cluster_summary = df_clustered.groupby('Cluster')[cluster_features].mean()
    cluster_names = _assign_cluster_stage_names(cluster_summary)
    cluster_palette = {
        idx: color for idx, color in zip(sorted(cluster_summary.index), ['#d62728', '#1f77b4', '#2ca02c'])
    }
    point_labels = df_clustered['Cluster'].map(cluster_names)

    ax2 = fig.add_subplot(gs[1, 0])
    sns.scatterplot(
        data=df_clustered,
        x='PCA1',
        y='PCA2',
        hue=point_labels,
        palette={v: cluster_palette[k] for k, v in cluster_names.items()},
        s=34,
        alpha=0.78,
        edgecolor='white',
        linewidth=0.3,
        ax=ax2,
    )
    ax2.set_title("茅台交易日聚类 (PCA降维图)")
    ax2.axhline(0, color='gray', lw=0.6, alpha=0.3)
    ax2.axvline(0, color='gray', lw=0.6, alpha=0.3)
    ax2.legend(title='市场阶段', fontsize=8, title_fontsize=9)
    ax2.grid(alpha=0.2)

    ax3 = fig.add_subplot(gs[1, 1])
    importances = pd.Series(classifier_model.feature_importances_, index=final_features).sort_values()
    importances.plot(kind='barh', ax=ax3, color='skyblue')
    ax3.set_title("随机森林特征重要性")

    ax4 = fig.add_subplot(gs[2, 0])
    sns.heatmap(confusion_matrix(y_cls_test, y_cls_pred), annot=True, fmt='d', cmap='Blues', ax=ax4)
    ax4.set_title("预测涨跌混淆矩阵")
    ax4.set_xlabel("预测标签")
    ax4.set_ylabel("真实标签")

    ax5 = fig.add_subplot(gs[2, 1])
    summary_plot = cluster_summary.rename(index=cluster_names)
    summary_plot.plot(kind='bar', ax=ax5, color=['#d62728', '#1f77b4', '#2ca02c'])
    ax5.set_title("不同市场阶段的指标均值")
    ax5.set_ylabel("标准化均值")
    ax5.axhline(0, color='gray', lw=0.8, alpha=0.6)
    max_abs = float(np.nanmax(np.abs(summary_plot.values)))
    ax5.set_ylim(-max_abs * 1.15, max_abs * 1.15)
    for container in ax5.containers:
        ax5.bar_label(container, fmt='%.2f', padding=2, fontsize=8)
    ax5.grid(axis='y', alpha=0.2)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_advanced_dashboard(
    stock_name: str,
    y_cls_test,
    y_cls_proba,
    learning_curve_data: dict,
    clustering_result: dict,
    multi_reg_result: dict,
    _supervised_data: dict,
    save_path: Path | None = None,
) -> None:
    """Advanced analytics dashboard: ROC, learning curve, elbow, silhouette, multi-model comparison."""
    fig = plt.figure(constrained_layout=True)
    fig.suptitle(f"{stock_name} 高级分析面板", fontsize=16, fontweight='bold')
    gs = fig.add_gridspec(3, 2)

    ax_roc = fig.add_subplot(gs[0, 0])
    fpr, tpr, _ = roc_curve(y_cls_test, y_cls_proba)
    ax_roc.plot(fpr, tpr, color='darkorange', lw=2)
    ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1)
    from sklearn.metrics import roc_auc_score
    auc_val = roc_auc_score(y_cls_test, y_cls_proba)
    ax_roc.set_title(f"ROC 曲线 (AUC={auc_val:.4f})")
    ax_roc.set_xlabel("假阳性率")
    ax_roc.set_ylabel("真阳性率")

    ax_lc = fig.add_subplot(gs[0, 1])
    lc = learning_curve_data
    sizes = lc['train_sizes']
    ax_lc.fill_between(
        sizes,
        np.array(lc['train_scores_mean']) - np.array(lc['train_scores_std']),
        np.array(lc['train_scores_mean']) + np.array(lc['train_scores_std']),
        alpha=0.15, color='blue',
    )
    ax_lc.fill_between(
        sizes,
        np.array(lc['val_scores_mean']) - np.array(lc['val_scores_std']),
        np.array(lc['val_scores_mean']) + np.array(lc['val_scores_std']),
        alpha=0.15, color='orange',
    )
    ax_lc.plot(sizes, lc['train_scores_mean'], 'o-', color='blue', label='训练集')
    ax_lc.plot(sizes, lc['val_scores_mean'], 'o-', color='orange', label='验证集')
    ax_lc.set_title("学习曲线 (随机森林分类)")
    ax_lc.set_xlabel("训练样本数")
    ax_lc.set_ylabel("准确率")
    ax_lc.legend(fontsize=8)

    elbow = clustering_result['elbow']
    ax_elbow = fig.add_subplot(gs[1, 0])
    ax_elbow.plot(elbow['k_range'], elbow['inertias'], 'bo-', linewidth=2)
    ax_elbow.set_title("聚类数参考曲线")
    ax_elbow.set_xlabel("聚类数 K")
    ax_elbow.set_ylabel("Inertia")

    ax_sil = fig.add_subplot(gs[1, 1])
    ax_sil.plot(elbow['k_range'], elbow['silhouette_scores'], 'gs-', linewidth=2, label='Silhouette')
    ax_sil_twin = ax_sil.twinx()
    ax_sil_twin.plot(elbow['k_range'], elbow['calinski_scores'], 'r^-', linewidth=2, label='Calinski-Harabasz')
    ax_sil.set_title("聚类质量评估指标")
    ax_sil.set_xlabel("聚类数 K")
    ax_sil.set_ylabel("Silhouette Score", color='green')
    ax_sil_twin.set_ylabel("Calinski-Harabasz", color='red')
    lines1, labels1 = ax_sil.get_legend_handles_labels()
    lines2, labels2 = ax_sil_twin.get_legend_handles_labels()
    ax_sil.legend(lines1 + lines2, labels1 + labels2, fontsize=8)

    mr = multi_reg_result['results']
    model_names = list(mr.keys())
    r2_vals = [mr[n]['r2'] for n in model_names]
    mae_vals = [mr[n]['mae'] for n in model_names]
    rmse_vals = [mr[n]['rmse'] for n in model_names]

    ax_r2 = fig.add_subplot(gs[2, 0])
    short_names = [n.replace('Regressor', '').replace('Regression', '') for n in model_names]
    bars = ax_r2.barh(short_names, r2_vals, color='skyblue')
    ax_r2.set_title("多模型 R² 对比")
    ax_r2.set_xlim(min(min(r2_vals) - 0.05, 0), 1.0)
    for bar in bars:
        ax_r2.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{bar.get_width():.4f}', va='center', fontsize=8,
        )

    ax_err = fig.add_subplot(gs[2, 1])
    x = np.arange(len(model_names))
    width = 0.35
    ax_err.bar(x - width / 2, mae_vals, width, label='MAE', color='#ff9896')
    ax_err.bar(x + width / 2, rmse_vals, width, label='RMSE', color='#c5b0d5')
    ax_err.set_title("多模型误差对比")
    ax_err.set_xticks(x)
    ax_err.set_xticklabels(short_names, rotation=15, fontsize=8)
    ax_err.legend(fontsize=8)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_ablation_dashboard(ablation_result: dict, save_path: Path | None = None) -> None:
    """Plot ablation comparison for classification metrics."""
    results = ablation_result['results'] if 'results' in ablation_result else ablation_result
    df = pd.DataFrame(results).T
    metric_map = {
        'cv_mean_accuracy': 'CV Accuracy',
        'test_accuracy': 'Test Accuracy',
        'test_roc_auc': 'ROC-AUC',
    }
    plot_df = df[list(metric_map.keys())].rename(columns=metric_map)

    fig, ax = plt.subplots(figsize=(11, 6))
    plot_df.plot(kind='bar', ax=ax, width=0.8)
    ax.set_title('消融实验结果对比')
    ax.set_xlabel('特征方案')
    ax.set_ylabel('分数')
    ax.grid(axis='y', alpha=0.2)
    ax.legend(fontsize=8)
    ax.tick_params(axis='x', rotation=0)

    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=2, fontsize=8)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
