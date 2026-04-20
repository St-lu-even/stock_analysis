import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_curve


def plot_eda_dashboard(
    stock_name: str,
    df: pd.DataFrame,
    eda_summary: dict,
    save_path: Path | None = None,
) -> None:
    """Generate EDA overview: distribution histograms, boxplots, correlation heatmap."""
    numeric_cols = eda_summary['numeric_columns']
    plot_cols = [c for c in numeric_cols if c not in ('Target_Class', 'Target_Reg')][:8]

    fig = plt.figure(constrained_layout=True)
    fig.suptitle(f"{stock_name} 探索性数据分析 (EDA)", fontsize=16, fontweight='bold')
    gs = fig.add_gridspec(3, 2)

    ax_hist = fig.add_subplot(gs[0, 0])
    df[plot_cols].hist(ax=ax_hist, bins=30, color='steelblue', alpha=0.7, grid=False)
    ax_hist.set_visible(False)

    gs_hist = gs[0, :].subgridspec(2, 4, hspace=0.5)
    for i, col in enumerate(plot_cols):
        ax = fig.add_subplot(gs_hist[i // 4, i % 4])
        ax.hist(df[col].dropna(), bins=30, color='steelblue', alpha=0.7, edgecolor='white')
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=7)

    ax_box = fig.add_subplot(gs[1, 0])
    box_cols = [c for c in ['Close', 'Volume', 'Amplitude', 'Volatility', 'RSI'] if c in df.columns]
    if box_cols:
        from sklearn.preprocessing import StandardScaler
        box_data = pd.DataFrame(
            StandardScaler().fit_transform(df[box_cols].dropna()),
            columns=box_cols,
        )
        box_data.boxplot(ax=ax_box, grid=False)
        ax_box.set_title("特征分布箱线图 (标准化后)", fontsize=10)
        ax_box.tick_params(axis='x', rotation=20, labelsize=8)

    ax_ts = fig.add_subplot(gs[1, 1])
    if 'Close' in df.columns:
        ax_ts.plot(df.index, df['Close'], color='#1f77b4', linewidth=1.0)
        if 'MA5' in df.columns:
            ax_ts.plot(df.index, df['MA5'], color='orange', linewidth=0.8, alpha=0.8, label='MA5')
        if 'MA20' in df.columns:
            ax_ts.plot(df.index, df['MA20'], color='green', linewidth=0.8, alpha=0.8, label='MA20')
        ax_ts.set_title("收盘价与均线走势", fontsize=10)
        ax_ts.legend(fontsize=8)

    ax_corr = fig.add_subplot(gs[2, :])
    corr = eda_summary['correlation_matrix']
    display_cols = [c for c in corr.columns if c not in ('Target_Class', 'Target_Reg')]
    mask = np.triu(np.ones_like(corr.loc[display_cols, display_cols], dtype=bool))
    sns.heatmap(
        corr.loc[display_cols, display_cols],
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        ax=ax_corr,
        annot_kws={'size': 7},
        square=True,
    )
    ax_corr.set_title("特征相关性矩阵 (下三角)", fontsize=10)
    ax_corr.tick_params(labelsize=7)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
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

    ax2 = fig.add_subplot(gs[1, 0])
    scatter = ax2.scatter(
        df_clustered['PCA1'],
        df_clustered['PCA2'],
        c=df_clustered['Cluster'],
        cmap='viridis',
        s=20,
        alpha=0.6,
    )
    ax2.set_title("市场状态聚类 (PCA降维图)")
    plt.colorbar(scatter, ax=ax2, label='Cluster ID')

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
    cluster_summary = df_clustered.groupby('Cluster')[cluster_features].mean()
    cluster_summary.plot(kind='bar', ax=ax5)
    ax5.set_title("不同聚类类别的指标均值")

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
    supervised_data: dict,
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
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")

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
    ax_elbow.set_title("Elbow Method (惯性值)")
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
