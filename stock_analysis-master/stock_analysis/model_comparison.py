# ============================================================
# 机器学习回归模型多维对比分析 (预测股票收盘价)
# ============================================================
import pandas as pd
import numpy as np
import datetime
import warnings
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager
import akshare as ak

# 机器学习回归模型导入
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings('ignore')


# ------------------------------------------------------------
# 1. 环境与中文字体配置
# ------------------------------------------------------------
def setup_chinese_font():
    plt.style.use('seaborn-v0_8-darkgrid')
    options = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'STHeiti', 'PingFang SC']
    system_fonts = [f.name for f in font_manager.fontManager.ttflist]
    best_font = next((f for f in options if f in system_fonts), None)
    if best_font:
        plt.rcParams['font.sans-serif'] = [best_font]
    plt.rcParams['axes.unicode_minus'] = False
    rcParams['figure.figsize'] = (16, 10)


setup_chinese_font()

# ------------------------------------------------------------
# 2. 数据获取与预处理 (使用与之前一致的逻辑)
# ------------------------------------------------------------
print("=" * 40)
stock_code = input(">> 请输入6位股票代码 (如 600519，直接回车默认600519): ").strip() or "600519"
stock_name = input(">> 请输入股票名称 (直接回车默认贵州茅台): ").strip() or "贵州茅台"
start_date = (datetime.datetime.now() - datetime.timedelta(days=365 * 3)).strftime("%Y%m%d")  # 取近3年数据加速运算
end_date = datetime.datetime.now().strftime("%Y%m%d")

print(f"\n📡 正在获取【{stock_name}】近三年数据并构建特征...")
df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
df = df.rename(columns={'日期': 'Date', '开盘': 'Open', '收盘': 'Close', '最高': 'High', '最低': 'Low',
                        '成交量': 'Volume', '成交额': 'Amount', '振幅': 'Amplitude', '涨跌幅': 'Change_Pct'})
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# 基础特征构建
df['MA5'] = df['Close'].rolling(5).mean()
df['MA20'] = df['Close'].rolling(20).mean()
df['Volatility'] = df['Close'].pct_change().rolling(20).std()
# 回归目标：预测下一天的收盘价
df['Target_Next_Close'] = df['Close'].shift(-1)

df_clean = df.dropna().copy()

# 特征选择与标准化
features = ['Open', 'High', 'Low', 'Close', 'Volume', 'Amount', 'Amplitude', 'MA5', 'MA20', 'Volatility']
X = df_clean[features]
y = df_clean['Target_Next_Close']

# 按时间顺序划分训练集和测试集 (避免未来函数，不使用随机打乱)
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
test_dates = df_clean.index[split_idx:]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------------------------
# 3. 模型定义与训练评估
# ------------------------------------------------------------
print("\n⚙️ 正在训练并对比多种回归模型...")

models = {
    "线性回归 (Linear Regression)": LinearRegression(),
    "Ridge回归 (L2正则化)": Ridge(alpha=10.0),
    "Lasso回归 (L1正则化)": Lasso(alpha=0.1),
    "随机森林回归 (Random Forest)": RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
    "梯度提升树 (GBDT)": GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
}

results = []
predictions = {}

for name, model in models.items():
    # 训练模型
    model.fit(X_train_scaled, y_train)
    # 预测测试集
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    # 计算评估指标
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    results.append({
        "模型": name,
        "R² (决定系数)": r2,
        "MAE (平均绝对误差)": mae,
        "RMSE (均方根误差)": rmse
    })
    print(f"✅ {name} 训练完成 | R²: {r2:.4f}")

df_results = pd.DataFrame(results).set_index("模型")

# ------------------------------------------------------------
# 4. 结果可视化展示
# ------------------------------------------------------------
fig = plt.figure(constrained_layout=True)
gs = fig.add_gridspec(2, 2)

# 图1：真实价格 vs 各模型预测价格曲线图 (全景)
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(test_dates, y_test.values, label='实际下一日收盘价', color='black', linewidth=2.5, zorder=10)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

for i, (name, y_pred) in enumerate(predictions.items()):
    ax1.plot(test_dates, y_pred, label=name, color=colors[i], alpha=0.7, linestyle='--')

ax1.set_title(f"【{stock_name}】测试集价格走势：实际 VS 多模型预测", fontsize=14)
ax1.set_ylabel("股票价格")
ax1.legend(loc='upper left')

# 图2：R² (决定系数) 对比柱状图
ax2 = fig.add_subplot(gs[1, 0])
# 过滤掉可能出现的极端负值（防止绘图比例失调）
r2_scores = df_results['R² (决定系数)'].clip(lower=-1)
bars = ax2.barh(df_results.index, r2_scores, color='skyblue')
ax2.set_title("模型解释力对比 (R² 越接近1越好)", fontsize=12)
ax2.set_xlim(min(r2_scores.min() - 0.1, 0), 1.0)
ax2.invert_yaxis()  # 让顶部显示第一个模型
# 添加数值标签
for bar in bars:
    ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
             f'{bar.get_width():.4f}', va='center')

# 图3：误差对比 (MAE & RMSE) 双柱状图
ax3 = fig.add_subplot(gs[1, 1])
x = np.arange(len(df_results.index))
width = 0.35

ax3.bar(x - width / 2, df_results['MAE (平均绝对误差)'], width, label='MAE', color='#ff9896')
ax3.bar(x + width / 2, df_results['RMSE (均方根误差)'], width, label='RMSE', color='#c5b0d5')

ax3.set_title("模型预测误差对比 (越小越好)", fontsize=12)
ax3.set_xticks(x)
ax3.set_xticklabels([name.split(' ')[0] for name in df_results.index], rotation=15)  # 简化标签名称
ax3.legend()

plt.suptitle("机器学习回归模型性能横向测评", fontsize=16, fontweight='bold')
plt.show()

# 打印最终数据表
print("\n" + "=" * 50)
print("📊 详细评估指标对比表：")
print("=" * 50)
print(df_results.round(4).to_string())
print("=" * 50)