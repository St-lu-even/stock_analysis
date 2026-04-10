# ============================================================
# 第一部分：环境准备与机器学习库导入
# ============================================================
import subprocess
import sys
import importlib
import pandas as pd
import numpy as np
import warnings
import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams, font_manager

# 机器学习核心组件
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, r2_score, mean_absolute_error)

warnings.filterwarnings('ignore')

def setup_chinese_font():
    plt.style.use('seaborn-v0_8-darkgrid')
    options = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'STHeiti', 'PingFang SC']
    system_fonts = [f.name for f in font_manager.fontManager.ttflist]
    best_font = next((f for f in options if f in system_fonts), None)
    if best_font:
        plt.rcParams['font.sans-serif'] = [best_font]
    plt.rcParams['axes.unicode_minus'] = False
    rcParams['figure.figsize'] = (15, 12)

setup_chinese_font()

import os
 os.environ['HTTP_PROXY'] = ""
os.environ['HTTPS_PROXY'] = ""
os.environ['no_proxy'] = "*"
# ============================================================
# 第二部分：数据获取与增强型预处理
# ============================================================
try:
    import akshare as ak
except ImportError:
    print("正在安装必要库...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "akshare"])
    import akshare as ak

print("\n" + "="*30 + " 任务配置 " + "="*30)
stock_code = input(">> 请输入6位股票代码 (如 600519): ").strip()
stock_name = input(">> 请输入股票名称: ").strip() or f"Stock_{stock_code}"
start_date = input(">> 起始日期 (默认5年前): ").strip() or (datetime.datetime.now() - datetime.timedelta(days=365*5)).strftime("%Y%m%d")
end_date = input(">> 结束日期 (默认今天): ").strip() or datetime.datetime.now().strftime("%Y%m%d")

print(f"\n📡 正在同步 【{stock_name}】 数据并构建指标...")
df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
column_mapping = {'日期': 'Date', '开盘': 'Open', '收盘': 'Close', '最高': 'High', '最低': 'Low',
                  '成交量': 'Volume', '成交额': 'Amount', '振幅': 'Amplitude', '涨跌幅': 'Change_Pct'}
df = df.rename(columns=column_mapping)
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df = df.ffill().bfill()

# 特征计算
df['MA5'] = df['Close'].rolling(5).mean()
df['MA20'] = df['Close'].rolling(20).mean()
df['Volatility'] = df['Close'].pct_change().rolling(20).std()
df['RSI'] = (df['Close'].diff().where(df['Close'].diff() > 0, 0).rolling(14).mean() /
             df['Close'].diff().abs().rolling(14).mean()) * 100
df['Target_Class'] = (df['Close'].shift(-1) > df['Close']).astype(int)
df['Target_Reg'] = df['Close'].shift(-1)
df_clean = df.dropna().copy()

# ============================================================
# 第三部分：防过拟合核心——特征降维
# ============================================================
raw_features = ['Open', 'High', 'Low', 'Close', 'Volume', 'Amount', 'Amplitude', 'MA5', 'MA20', 'Volatility', 'RSI']
corr_matrix = df_clean[raw_features].corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
final_features = [f for f in raw_features if f not in to_drop]

print(f"✅ 特征降维完成！剔除冗余: {to_drop}")
print(f"✅ 保留核心特征: {final_features}")

# 数据标准化
scaler = StandardScaler()
X_all = scaler.fit_transform(df_clean[final_features])
y_cls = df_clean['Target_Class'].values
y_reg = df_clean['Target_Reg'].values

# ============================================================
# 第四部分：分类与回归任务 (滚动验证 + 弱化参数)
# ============================================================
split_idx = int(len(X_all) * 0.8)
X_train, X_test = X_all[:split_idx], X_all[split_idx:]
y_cls_train, y_cls_test = y_cls[:split_idx], y_cls[split_idx:]
y_reg_train, y_reg_test = y_reg[:split_idx], y_reg[split_idx:]

print("\n" + "="*30 + " 分类预测 (防过拟合) " + "="*30)
tscv = TimeSeriesSplit(n_splits=5)
# 弱化学习器：限制深度、增加叶子节点样本量
clf = RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=20, random_state=42)
cv_results = cross_val_score(clf, X_train, y_cls_train, cv=tscv)
clf.fit(X_train, y_cls_train)
y_cls_pred = clf.predict(X_test)

print(f"📈 滚动交叉验证平均准确率: {cv_results.mean():.4f}")
print(f"📉 最终测试集准确率: {accuracy_score(y_cls_test, y_cls_pred):.4f}")

print("\n" + "="*30 + " 回归预测 (正则化) " + "="*30)
# 使用 Ridge 正则化
reg = Ridge(alpha=10.0)
reg.fit(X_train, y_reg_train)
y_reg_pred = reg.predict(X_test)
print(f"🏠 Ridge回归测试集 R²: {r2_score(y_reg_test, y_reg_pred):.4f}")

# ============================================================
# 第五部分：聚类任务——市场风格挖掘
# ============================================================
print("\n" + "="*30 + " 聚类分析 (K-Means) " + "="*30)
# 选取能反映波动、收益和活跃度的特征进行聚类
cluster_features = ['Volatility', 'Change_Pct', 'Amplitude']
cluster_data = scaler.fit_transform(df_clean[cluster_features])

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean['Cluster'] = kmeans.fit_predict(cluster_data)

# PCA降维以便展示聚类效果
pca = PCA(n_components=2)
pca_data = pca.fit_transform(cluster_data)
df_clean['PCA1'] = pca_data[:, 0]
df_clean['PCA2'] = pca_data[:, 1]

print("✅ 聚类完成，已识别 3 种市场风格状态。")

# ============================================================
# 第六部分：可视化汇总
# ============================================================
fig = plt.figure(constrained_layout=True)
gs = fig.add_gridspec(3, 2)

# 1. 回归对比
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(df_clean.index[split_idx:], y_reg_test, label='实际价格', color='black', alpha=0.6)
ax1.plot(df_clean.index[split_idx:], y_reg_pred, label='预测趋势', color='red', linestyle='--')
ax1.set_title(f"{stock_name} 价格回归预测（测试集）")
ax1.legend()

# 2. 聚类展示 (PCA降维)
ax2 = fig.add_subplot(gs[1, 0])
scatter = ax2.scatter(df_clean['PCA1'], df_clean['PCA2'], c=df_clean['Cluster'], cmap='viridis', s=20, alpha=0.6)
ax2.set_title("市场状态聚类 (PCA降维图)")
plt.colorbar(scatter, ax=ax2, label='Cluster ID')

# 3. 特征重要性
ax3 = fig.add_subplot(gs[1, 1])
importances = pd.Series(clf.feature_importances_, index=final_features).sort_values()
importances.plot(kind='barh', ax=ax3, color='skyblue')
ax3.set_title("弱化分类器的特征贡献度")

# 4. 混淆矩阵
ax4 = fig.add_subplot(gs[2, 0])
sns.heatmap(confusion_matrix(y_cls_test, y_cls_pred), annot=True, fmt='d', cmap='Blues', ax=ax4)
ax4.set_title("预测涨跌混淆矩阵")

# 5. 聚类中心均值分析
ax5 = fig.add_subplot(gs[2, 1])
cluster_summary = df_clean.groupby('Cluster')[cluster_features].mean()
cluster_summary.plot(kind='bar', ax=ax5)
ax5.set_title("不同聚类类别的指标均值")

plt.show()

print("\n✅ 全流程分析已执行完毕。")