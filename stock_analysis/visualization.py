import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix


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
    fig = plt.figure(constrained_layout=True)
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
    ax3.set_title("弱化分类器的特征贡献度")

    ax4 = fig.add_subplot(gs[2, 0])
    sns.heatmap(confusion_matrix(y_cls_test, y_cls_pred), annot=True, fmt='d', cmap='Blues', ax=ax4)
    ax4.set_title("预测涨跌混淆矩阵")

    ax5 = fig.add_subplot(gs[2, 1])
    cluster_summary = df_clustered.groupby('Cluster')[cluster_features].mean()
    cluster_summary.plot(kind='bar', ax=ax5)
    ax5.set_title("不同聚类类别的指标均值")

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
