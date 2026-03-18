# ============================
# 第一部分：环境准备与依赖检查
# ============================

import subprocess
import sys
import importlib
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')


def install_package(package_name, mirror_url=None):
    """安装Python包"""
    try:
        if mirror_url:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name, "-i", mirror_url])
        else:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        print(f"✓ 成功安装 {package_name}")
    except subprocess.CalledProcessError as e:
        print(f"✗ 安装 {package_name} 失败: {e}")
        return False
    return True


def check_and_install_packages():
    """检查并安装必要的Python包"""
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'scikit-learn': 'scikit-learn',
        'akshare': 'akshare'
    }

    print("=" * 60)
    print("开始检查并安装必要的Python包")
    print("=" * 60)

    # 检查并安装基本包
    for package_name, import_name in required_packages.items():
        try:
            importlib.import_module(import_name)
            print(f"✓ {package_name} 已安装")
        except ImportError:
            print(f"✗ {package_name} 未安装，正在安装...")

            # 特殊处理akshare，使用清华镜像
            if package_name == 'akshare':
                success = install_package(package_name, "https://pypi.tuna.tsinghua.edu.cn/simple")
            else:
                success = install_package(package_name)

            if not success:
                print(f"警告: {package_name} 安装失败，可能会影响后续代码运行")

    print("=" * 60)
    print("环境检查完成！")
    print("=" * 60)


# 执行环境检查
check_and_install_packages()

# ============================
# 第二部分：导入其他必要的库
# ============================

# 数据可视化库
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

rcParams['figure.figsize'] = (12, 8)
plt.style.use('seaborn-v0_8-darkgrid')

# 机器学习库
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)

print("所有库已导入成功！")

# ============================
# 第三部分：数据获取与预处理
# ============================

# 1. 导入AKShare库
try:
    import akshare as ak

    print("AKShare库导入成功！")
except ImportError:
    print("AKShare库未安装，请先运行：pip install akshare")
    print("或使用清华镜像：pip install akshare -i https://pypi.tuna.tsinghua.edu.cn/simple")

# 2. 选择A股股票并下载数据
stock_code = "600519"  # 贵州茅台
stock_name = "贵州茅台"
start_date = "20200101"
end_date = "20250316"

print(f"正在下载{stock_name}({stock_code})从{start_date}到{end_date}的股票数据...")

# 使用AKShare下载A股历史数据
df = ak.stock_zh_a_hist(
    symbol=stock_code,
    period="daily",
    start_date=start_date,
    end_date=end_date,
    adjust="qfq"  # 前复权
)

print(f"数据下载完成！数据集形状: {df.shape}")

# 3. 数据基本信息
print("\n" + "=" * 50)
print("数据基本信息:")
print("=" * 50)
print(f"数据集形状: {df.shape}")
print(f"时间范围: {df['日期'].min()} 到 {df['日期'].max()}")
print(f"总交易日数: {len(df)}")
print("\n前5行数据:")
print(df.head())
print("\n数据统计描述:")
print(df.describe())
print("\n列名信息:")
print(df.columns.tolist())
print("\n检查缺失值:")
print(df.isnull().sum())

# 4. 重命名列名为英文
column_mapping = {
    '日期': 'Date',
    '开盘': 'Open',
    '收盘': 'Close',
    '最高': 'High',
    '最低': 'Low',
    '成交量': 'Volume',
    '成交额': 'Amount',
    '振幅': 'Amplitude',
    '涨跌幅': 'Change_Pct',
    '涨跌额': 'Change_Amount',
    '换手率': 'Turnover_Rate'
}

df = df.rename(columns=column_mapping)

# 5. 数据预处理
print("\n" + "=" * 50)
print("数据预处理:")
print("=" * 50)

# 将日期列转换为datetime格式
df['Date'] = pd.to_datetime(df['Date'])

# 按日期排序
df = df.sort_values('Date')

# 设置日期为索引
df.set_index('Date', inplace=True)

# 检查并处理缺失值 - 修复这里，使用正确的方法
print(f"处理前缺失值数量: {df.isnull().sum().sum()}")

# 方法1：使用ffill()和bfill()方法
df = df.ffill()  # 前向填充
df = df.bfill()  # 后向填充

# 或者方法2：使用fillna()，但不使用method参数
# df = df.fillna(method='ffill')
# df = df.fillna(method='bfill')

print(f"处理后缺失值数量: {df.isnull().sum().sum()}")

print("\n处理后的数据前5行:")
print(df.head())
print(f"\n处理后的数据集形状: {df.shape}")

# ============================
# 第四部分：特征工程
# ============================

# 1. 计算基本技术指标
print("开始计算技术指标...")

# 计算日收益率
df['Return'] = df['Close'].pct_change() * 100

# 计算对数收益率
df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1)) * 100

# 计算价格波动率
df['Volatility'] = df['Return'].rolling(window=20).std()

# 计算简单移动平均线
df['MA_5'] = df['Close'].rolling(window=5).mean()
df['MA_10'] = df['Close'].rolling(window=10).mean()
df['MA_20'] = df['Close'].rolling(window=20).mean()
df['MA_50'] = df['Close'].rolling(window=50).mean()

# 计算移动平均线的距离
df['Distance_MA5'] = (df['Close'] - df['MA_5']) / df['MA_5'] * 100
df['Distance_MA20'] = (df['Close'] - df['MA_20']) / df['MA_20'] * 100
df['Distance_MA50'] = (df['Close'] - df['MA_50']) / df['MA_50'] * 100

# 计算价格通道
df['High_20'] = df['High'].rolling(window=20).max()
df['Low_20'] = df['Low'].rolling(window=20).min()
df['Channel_Position'] = (df['Close'] - df['Low_20']) / (df['High_20'] - df['Low_20']) * 100

# 计算成交量变化率
df['Volume_Change'] = df['Volume'].pct_change() * 100

# 计算价格变化
df['Price_Change'] = df['Close'] - df['Open']
df['High_Low_Range'] = (df['High'] - df['Low']) / df['Close'] * 100


# 计算相对强弱指数(RSI)
def calculate_rsi(prices, period=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


df['RSI'] = calculate_rsi(df['Close'], period=14)


# 计算MACD指标
def calculate_macd(prices, fast=12, slow=26, signal=9):
    exp1 = prices.ewm(span=fast, adjust=False).mean()
    exp2 = prices.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line
    return macd, signal_line, histogram


df['MACD'], df['MACD_Signal'], df['MACD_Histogram'] = calculate_macd(df['Close'])

# 计算布林带
df['BB_Middle'] = df['Close'].rolling(window=20).mean()
df['BB_Std'] = df['Close'].rolling(window=20).std()
df['BB_Upper'] = df['BB_Middle'] + 2 * df['BB_Std']
df['BB_Lower'] = df['BB_Middle'] - 2 * df['BB_Std']
df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle'] * 100

# 计算动量指标
df['Momentum_5'] = df['Close'] - df['Close'].shift(5)
df['Momentum_10'] = df['Close'] - df['Close'].shift(10)

# 计算成交量加权平均价格(VWAP)
df['VWAP'] = (df['Amount'] / df['Volume']).rolling(window=20).mean()

# 2. 创建目标变量
# 分类任务：预测下一日涨跌
df['Target_Class'] = (df['Close'].shift(-1) > df['Close']).astype(int)

# 回归任务：预测下一日收盘价
df['Target_Reg'] = df['Close'].shift(-1)

# 删除包含NaN值的行
df_clean = df.dropna().copy()

print(f"特征工程完成！原始数据行数: {len(df)}，清洗后数据行数: {len(df_clean)}")
print(f"特征数量: {len(df_clean.columns)}")

# 3. 选择用于模型的特征
feature_columns = [
    'Open', 'High', 'Low', 'Close', 'Volume', 'Amount',
    'Amplitude', 'Change_Pct', 'Turnover_Rate',
    'Return', 'Log_Return', 'Volatility',
    'MA_5', 'MA_10', 'MA_20', 'MA_50',
    'Distance_MA5', 'Distance_MA20', 'Distance_MA50',
    'Channel_Position', 'Volume_Change',
    'Price_Change', 'High_Low_Range',
    'RSI', 'MACD', 'MACD_Signal', 'MACD_Histogram',
    'BB_Middle', 'BB_Upper', 'BB_Lower', 'BB_Width',
    'Momentum_5', 'Momentum_10', 'VWAP'
]

print(f"\n选择用于模型的特征数量: {len(feature_columns)}")

# ============================
# 第五部分：数据可视化分析
# ============================

# 1. 绘制股价走势图
plt.figure(figsize=(15, 10))

# 子图1：股价走势
plt.subplot(3, 2, 1)
plt.plot(df_clean.index, df_clean['Close'], label='收盘价', color='blue', linewidth=1)
plt.plot(df_clean.index, df_clean['MA_20'], label='20日均线', color='red', linewidth=1, alpha=0.7)
plt.plot(df_clean.index, df_clean['MA_50'], label='50日均线', color='green', linewidth=1, alpha=0.7)
plt.title(f'{stock_name}({stock_code}) 股价走势图')
plt.xlabel('日期')
plt.ylabel('价格(元)')
plt.legend()
plt.grid(True, alpha=0.3)

# 子图2：成交量
plt.subplot(3, 2, 2)
plt.bar(df_clean.index, df_clean['Volume'] / 1e6, color='gray', alpha=0.7)
plt.title('成交量(百万股)')
plt.xlabel('日期')
plt.ylabel('成交量')
plt.grid(True, alpha=0.3)

# 子图3：RSI指标
plt.subplot(3, 2, 3)
plt.plot(df_clean.index, df_clean['RSI'], label='RSI', color='purple', linewidth=1)
plt.axhline(y=70, color='r', linestyle='--', alpha=0.5, label='超买线(70)')
plt.axhline(y=30, color='g', linestyle='--', alpha=0.5, label='超卖线(30)')
plt.axhline(y=50, color='gray', linestyle='-', alpha=0.3)
plt.title('RSI相对强弱指数')
plt.xlabel('日期')
plt.ylabel('RSI值')
plt.legend()
plt.grid(True, alpha=0.3)

# 子图4：MACD指标
plt.subplot(3, 2, 4)
plt.plot(df_clean.index, df_clean['MACD'], label='MACD', color='blue', linewidth=1)
plt.plot(df_clean.index, df_clean['MACD_Signal'], label='信号线', color='red', linewidth=1)
plt.bar(df_clean.index, df_clean['MACD_Histogram'], label='柱状图', color='gray', alpha=0.5)
plt.title('MACD指标')
plt.xlabel('日期')
plt.ylabel('MACD值')
plt.legend()
plt.grid(True, alpha=0.3)

# 子图5：布林带
plt.subplot(3, 2, 5)
plt.plot(df_clean.index, df_clean['Close'], label='收盘价', color='blue', linewidth=1, alpha=0.7)
plt.plot(df_clean.index, df_clean['BB_Upper'], label='上轨', color='red', linewidth=0.5, linestyle='--')
plt.plot(df_clean.index, df_clean['BB_Middle'], label='中轨', color='green', linewidth=0.5)
plt.plot(df_clean.index, df_clean['BB_Lower'], label='下轨', color='red', linewidth=0.5, linestyle='--')
plt.fill_between(df_clean.index, df_clean['BB_Upper'], df_clean['BB_Lower'], color='gray', alpha=0.1)
plt.title('布林带')
plt.xlabel('日期')
plt.ylabel('价格(元)')
plt.legend()
plt.grid(True, alpha=0.3)

# 子图6：收益率分布
plt.subplot(3, 2, 6)
plt.hist(df_clean['Return'].dropna(), bins=50, color='skyblue', edgecolor='black', alpha=0.7)
plt.title('日收益率分布')
plt.xlabel('收益率(%)')
plt.ylabel('频数')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 2. 特征相关性热图
plt.figure(figsize=(12, 10))
correlation_cols = ['Close', 'Volume', 'Return', 'Volatility', 'RSI', 'MACD', 'MA_20', 'BB_Width']
corr_matrix = df_clean[correlation_cols].corr()

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('特征相关性热图')
plt.tight_layout()
plt.show()

# 3. 目标变量分布
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
class_counts = df_clean['Target_Class'].value_counts()
plt.bar(['跌(0)', '涨(1)'], class_counts.values, color=['red', 'green'], alpha=0.7)
plt.title('涨跌分类分布')
plt.ylabel('样本数量')
for i, v in enumerate(class_counts.values):
    plt.text(i, v + 5, str(v), ha='center', va='bottom')

plt.subplot(1, 2, 2)
plt.hist(df_clean['Target_Reg'].dropna(), bins=50, color='orange', edgecolor='black', alpha=0.7)
plt.title('目标收盘价分布')
plt.xlabel('收盘价(元)')
plt.ylabel('频数')

plt.tight_layout()
plt.show()

# ============================
# 第六部分：数据准备与划分
# ============================

# 1. 准备特征和目标变量
X = df_clean[feature_columns].copy()
y_class = df_clean['Target_Class'].copy()
y_reg = df_clean['Target_Reg'].copy()

print(f"特征矩阵形状: {X.shape}")
print(f"分类目标形状: {y_class.shape}")
print(f"回归目标形状: {y_reg.shape}")

# 2. 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

print("\n数据标准化完成！")
print(f"标准化后特征矩阵形状: {X_scaled_df.shape}")

# 3. 划分训练集和测试集
# 分类任务
X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
    X_scaled_df, y_class, test_size=0.2, random_state=42, shuffle=False
)

# 回归任务
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_scaled_df, y_reg, test_size=0.2, random_state=42, shuffle=False
)

print("\n数据划分完成：")
print(f"分类任务 - 训练集: {X_train_class.shape}, 测试集: {X_test_class.shape}")
print(f"回归任务 - 训练集: {X_train_reg.shape}, 测试集: {X_test_reg.shape}")

# ============================
# 第七部分：分类任务
# ============================

print("=" * 60)
print("分类任务：股票涨跌预测")
print("=" * 60)

# 1. 定义分类模型
classifiers = {
    "逻辑回归": LogisticRegression(random_state=42, max_iter=1000),
    "决策树": DecisionTreeClassifier(random_state=42, max_depth=5),
    "随机森林": RandomForestClassifier(random_state=42, n_estimators=100, max_depth=5),
    "K近邻": KNeighborsClassifier(n_neighbors=5),
    "支持向量机": SVC(random_state=42, probability=True),
    "梯度提升": GradientBoostingClassifier(random_state=42, n_estimators=100, max_depth=3)
}

# 2. 训练和评估分类模型
classification_results = []

for name, clf in classifiers.items():
    print(f"\n训练 {name} 模型...")

    # 训练模型
    clf.fit(X_train_class, y_train_class)

    # 预测
    y_pred = clf.predict(X_test_class)
    y_pred_proba = clf.predict_proba(X_test_class)[:, 1] if hasattr(clf, "predict_proba") else None

    # 计算评估指标
    accuracy = accuracy_score(y_test_class, y_pred)
    precision = precision_score(y_test_class, y_pred, zero_division=0)
    recall = recall_score(y_test_class, y_pred, zero_division=0)
    f1 = f1_score(y_test_class, y_pred, zero_division=0)

    # 计算AUC
    auc = roc_auc_score(y_test_class, y_pred_proba) if y_pred_proba is not None else None

    # 保存结果
    result = {
        '模型': name,
        '准确率': accuracy,
        '精确率': precision,
        '召回率': recall,
        'F1分数': f1,
        'AUC': auc
    }
    classification_results.append(result)

    # 打印结果
    print(f"准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
    if auc is not None:
        print(f"AUC: {auc:.4f}")

    # 打印分类报告
    print("\n分类报告:")
    print(classification_report(y_test_class, y_pred, zero_division=0))

# 3. 汇总分类结果
classification_df = pd.DataFrame(classification_results)
print("\n" + "=" * 60)
print("分类模型性能汇总:")
print("=" * 60)
print(classification_df.to_string(index=False))

# 4. 可视化分类结果
plt.figure(figsize=(15, 10))

# 子图1：模型性能比较
plt.subplot(2, 2, 1)
models = classification_df['模型']
metrics = ['准确率', '精确率', '召回率', 'F1分数']
x = np.arange(len(models))
width = 0.2

for i, metric in enumerate(metrics):
    values = classification_df[metric].values
    plt.bar(x + i * width, values, width, label=metric)

plt.xlabel('模型')
plt.ylabel('分数')
plt.title('分类模型性能比较')
plt.xticks(x + width * 1.5, models, rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)

# 子图2：最佳模型的混淆矩阵
best_model_name = classification_df.loc[classification_df['准确率'].idxmax(), '模型']
best_model = classifiers[best_model_name]
best_model.fit(X_train_class, y_train_class)
y_pred_best = best_model.predict(X_test_class)

plt.subplot(2, 2, 2)
cm = confusion_matrix(y_test_class, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['预测跌', '预测涨'],
            yticklabels=['实际跌', '实际涨'])
plt.title(f'{best_model_name}混淆矩阵')
plt.ylabel('真实标签')
plt.xlabel('预测标签')

# 子图3：ROC曲线
plt.subplot(2, 2, 3)
for name, clf in classifiers.items():
    if hasattr(clf, "predict_proba"):
        clf.fit(X_train_class, y_train_class)
        y_pred_proba = clf.predict_proba(X_test_class)[:, 1]
        fpr, tpr, _ = roc_curve(y_test_class, y_pred_proba)
        auc_score = roc_auc_score(y_test_class, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc_score:.3f})')

plt.plot([0, 1], [0, 1], 'k--', label='随机猜测')
plt.xlabel('假正率')
plt.ylabel('真正率')
plt.title('ROC曲线')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)

# 子图4：特征重要性
plt.subplot(2, 2, 4)
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        '特征': X.columns,
        '重要性': best_model.feature_importances_
    })
    feature_importance = feature_importance.sort_values('重要性', ascending=False).head(10)

    plt.barh(range(len(feature_importance)), feature_importance['重要性'].values)
    plt.yticks(range(len(feature_importance)), feature_importance['特征'].values)
    plt.xlabel('特征重要性')
    plt.title(f'{best_model_name}特征重要性Top10')
    plt.gca().invert_yaxis()
else:
    if hasattr(best_model, 'coef_'):
        coef_importance = pd.DataFrame({
            '特征': X.columns,
            '重要性': np.abs(best_model.coef_[0])
        })
        coef_importance = coef_importance.sort_values('重要性', ascending=False).head(10)

        plt.barh(range(len(coef_importance)), coef_importance['重要性'].values)
        plt.yticks(range(len(coef_importance)), coef_importance['特征'].values)
        plt.xlabel('系数绝对值')
        plt.title(f'{best_model_name}特征重要性Top10')
        plt.gca().invert_yaxis()
    else:
        plt.text(0.5, 0.5, '该模型不支持特征重要性分析',
                 ha='center', va='center', fontsize=12)
        plt.title('特征重要性分析')

plt.tight_layout()
plt.show()

print(f"\n最佳分类模型: {best_model_name}")
print(f"测试集准确率: {classification_df.loc[classification_df['准确率'].idxmax(), '准确率']:.4f}")

# ============================
# 第八部分：回归任务
# ============================

print("\n" + "=" * 60)
print("回归任务：股票价格预测")
print("=" * 60)

# 1. 定义回归模型
regressors = {
    "线性回归": LinearRegression(),
    "决策树回归": DecisionTreeRegressor(random_state=42, max_depth=5),
    "随机森林回归": RandomForestRegressor(random_state=42, n_estimators=100, max_depth=5)
}

# 2. 训练和评估回归模型
regression_results = []

for name, reg in regressors.items():
    print(f"\n训练 {name} 模型...")

    # 训练模型
    reg.fit(X_train_reg, y_train_reg)

    # 预测
    y_pred = reg.predict(X_test_reg)

    # 计算评估指标
    mse = mean_squared_error(y_test_reg, y_pred)
    mae = mean_absolute_error(y_test_reg, y_pred)
    r2 = r2_score(y_test_reg, y_pred)

    # 保存结果
    result = {
        '模型': name,
        '均方误差(MSE)': mse,
        '平均绝对误差(MAE)': mae,
        'R²分数': r2
    }
    regression_results.append(result)

    # 打印结果
    print(f"均方误差(MSE): {mse:.4f}")
    print(f"平均绝对误差(MAE): {mae:.4f}")
    print(f"R²分数: {r2:.4f}")

# 3. 汇总回归结果
regression_df = pd.DataFrame(regression_results)
print("\n" + "=" * 60)
print("回归模型性能汇总:")
print("=" * 60)
print(regression_df.to_string(index=False))

# 4. 可视化回归结果
plt.figure(figsize=(15, 10))

# 子图1：实际vs预测价格
for i, (name, reg) in enumerate(regressors.items(), 1):
    plt.subplot(2, 3, i)
    reg.fit(X_train_reg, y_train_reg)
    y_pred = reg.predict(X_test_reg)

    plt.scatter(y_test_reg, y_pred, alpha=0.5, s=10)
    plt.plot([y_test_reg.min(), y_test_reg.max()],
             [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2)
    plt.xlabel('实际价格')
    plt.ylabel('预测价格')
    plt.title(f'{name}\nR²={r2_score(y_test_reg, y_pred):.4f}')
    plt.grid(True, alpha=0.3)

# 子图2：预测误差分布
plt.subplot(2, 3, 4)
for name, reg in regressors.items():
    reg.fit(X_train_reg, y_train_reg)
    y_pred = reg.predict(X_test_reg)
    errors = y_test_reg - y_pred
    plt.hist(errors, bins=30, alpha=0.5, label=name, density=True)

plt.xlabel('预测误差')
plt.ylabel('密度')
plt.title('预测误差分布')
plt.legend()
plt.grid(True, alpha=0.3)

# 子图3：时间序列预测
plt.subplot(2, 3, 5)
best_reg_name = regression_df.loc[regression_df['R²分数'].idxmax(), '模型']
best_reg = regressors[best_reg_name]
best_reg.fit(X_train_reg, y_train_reg)
y_pred_best = best_reg.predict(X_test_reg)

test_dates = X_test_reg.index[:100]
y_test_actual = y_test_reg.iloc[:100]
y_test_pred = y_pred_best[:100]

plt.plot(test_dates, y_test_actual, label='实际价格', color='blue', linewidth=2)
plt.plot(test_dates, y_test_pred, label='预测价格', color='red', linewidth=1, linestyle='--')
plt.xlabel('日期')
plt.ylabel('价格(元)')
plt.title(f'{best_reg_name}价格预测对比')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 子图4：特征重要性
plt.subplot(2, 3, 6)
if hasattr(best_reg, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        '特征': X.columns,
        '重要性': best_reg.feature_importances_
    })
    feature_importance = feature_importance.sort_values('重要性', ascending=False).head(10)

    plt.barh(range(len(feature_importance)), feature_importance['重要性'].values)
    plt.yticks(range(len(feature_importance)), feature_importance['特征'].values)
    plt.xlabel('特征重要性')
    plt.title(f'{best_reg_name}特征重要性Top10')
    plt.gca().invert_yaxis()
else:
    if hasattr(best_reg, 'coef_'):
        coef_importance = pd.DataFrame({
            '特征': X.columns,
            '重要性': np.abs(best_reg.coef_)
        })
        coef_importance = coef_importance.sort_values('重要性', ascending=False).head(10)

        plt.barh(range(len(coef_importance)), coef_importance['重要性'].values)
        plt.yticks(range(len(coef_importance)), coef_importance['特征'].values)
        plt.xlabel('系数绝对值')
        plt.title(f'{best_reg_name}特征重要性Top10')
        plt.gca().invert_yaxis()
    else:
        plt.text(0.5, 0.5, '该模型不支持特征重要性分析',
                 ha='center', va='center', fontsize=12)
        plt.title('特征重要性分析')

plt.tight_layout()
plt.show()

print(f"\n最佳回归模型: {best_reg_name}")
print(f"测试集R²分数: {regression_df.loc[regression_df['R²分数'].idxmax(), 'R²分数']:.4f}")

# ============================
# 第九部分：聚类任务
# ============================

print("\n" + "=" * 60)
print("聚类任务：股票风格分类")
print("=" * 60)

# 1. 准备聚类特征
clustering_features = ['Volatility', 'Return', 'Volume', 'Turnover_Rate', 'RSI', 'Change_Pct']
clustering_data = df_clean[clustering_features].copy()

print(f"聚类数据形状: {clustering_data.shape}")
print(f"聚类特征: {clustering_features}")

# 2. 数据标准化
scaler_cluster = StandardScaler()
clustering_scaled = scaler_cluster.fit_transform(clustering_data)

# 3. 确定最佳聚类数量
inertia = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(clustering_scaled)
    inertia.append(kmeans.inertia_)

# 4. 可视化肘部法则
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(k_range, inertia, 'bo-')
plt.xlabel('聚类数量(k)')
plt.ylabel('惯性(Inertia)')
plt.title('肘部法则: 确定最佳聚类数量')
plt.grid(True, alpha=0.3)
plt.scatter(k_range, inertia, color='red', s=50, zorder=5)

# 5. 执行K-means聚类
k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(clustering_scaled)
df_clean['Cluster'] = clusters

# 6. 分析聚类结果
cluster_counts = df_clean['Cluster'].value_counts().sort_index()
print(f"\n聚类结果分布:")
for cluster_id, count in cluster_counts.items():
    print(f"聚类{cluster_id}: {count}个样本 ({count / len(df_clean) * 100:.1f}%)")

cluster_means = df_clean.groupby('Cluster')[clustering_features].mean()
print("\n各聚类特征均值:")
print(cluster_means)

# 7. 可视化聚类结果
plt.subplot(1, 2, 2)
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
clustering_pca = pca.fit_transform(clustering_scaled)
centers_pca = pca.transform(kmeans.cluster_centers_)
scatter = plt.scatter(clustering_pca[:, 0], clustering_pca[:, 1],
                      c=clusters, cmap='viridis', alpha=0.6, s=30)
plt.scatter(centers_pca[:, 0], centers_pca[:, 1],
            c='red', marker='X', s=200, label='聚类中心')
plt.xlabel('主成分1')
plt.ylabel('主成分2')
plt.title(f'K-means聚类结果 (k={k})')
plt.legend()
plt.colorbar(scatter, label='聚类标签')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 8. 聚类特征分析
plt.figure(figsize=(15, 10))
for i, feature in enumerate(clustering_features, 1):
    plt.subplot(2, 3, i)
    data_to_plot = [df_clean[df_clean['Cluster'] == j][feature] for j in range(k)]
    plt.boxplot(data_to_plot, labels=[f'聚类{j}' for j in range(k)])
    plt.title(f'{feature}分布')
    plt.ylabel(feature)
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 9. 聚类特征热图
plt.figure(figsize=(10, 8))
cluster_means_normalized = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
sns.heatmap(cluster_means_normalized.T, annot=True, cmap='YlOrRd',
            cbar_kws={'label': '归一化特征值'})
plt.title('聚类特征热图')
plt.xlabel('聚类')
plt.ylabel('特征')
plt.tight_layout()
plt.show()

# 10. 解释聚类结果
print("\n" + "=" * 60)
print("聚类结果解释:")
print("=" * 60)

for cluster_id in range(k):
    cluster_data = cluster_means.loc[cluster_id]

    print(f"\n聚类{cluster_id}特征分析:")
    print(f"样本数量: {cluster_counts[cluster_id]} ({cluster_counts[cluster_id] / len(df_clean) * 100:.1f}%)")

    volatility = cluster_data['Volatility']
    returns = cluster_data['Return']

    if volatility > cluster_means['Volatility'].mean() and returns > cluster_means['Return'].mean():
        style = "高风险高收益型"
    elif volatility < cluster_means['Volatility'].mean() and returns > cluster_means['Return'].mean():
        style = "稳健增长型"
    elif volatility < cluster_means['Volatility'].mean() and returns < cluster_means['Return'].mean():
        style = "低波动防御型"
    else:
        style = "混合型"

    print(f"股票风格: {style}")
    print(f"波动率: {volatility:.4f} (平均: {cluster_means['Volatility'].mean():.4f})")
    print(f"收益率: {returns:.4f} (平均: {cluster_means['Return'].mean():.4f})")

# ============================
# 第十部分：项目总结
# ============================

print("\n" + "=" * 60)
print("项目总结与综合分析")
print("=" * 60)

print("\n一、项目概述")
print("-" * 40)
print(f"股票代码: {stock_code} ({stock_name})")
print(f"数据时间范围: {df_clean.index.min().date()} 到 {df_clean.index.max().date()}")
print(f"总交易日数: {len(df_clean)}")
print(f"特征数量: {len(feature_columns)}")
print(f"机器学习任务: 分类(涨跌预测) + 回归(价格预测) + 聚类(风格分类)")

print("\n二、分类任务总结（涨跌预测）")
print("-" * 40)
best_class_model = classification_df.loc[classification_df['准确率'].idxmax(), '模型']
best_class_accuracy = classification_df.loc[classification_df['准确率'].idxmax(), '准确率']
print(f"最佳模型: {best_class_model}")
print(f"测试集准确率: {best_class_accuracy:.4f}")
print("\n所有模型性能排序:")
classification_sorted = classification_df.sort_values('准确率', ascending=False)
for i, row in classification_sorted.iterrows():
    print(f"  {i + 1}. {row['模型']}: 准确率={row['准确率']:.4f}, F1分数={row['F1分数']:.4f}")

print("\n三、回归任务总结（价格预测）")
print("-" * 40)
best_reg_model = regression_df.loc[regression_df['R²分数'].idxmax(), '模型']
best_reg_r2 = regression_df.loc[regression_df['R²分数'].idxmax(), 'R²分数']
print(f"最佳模型: {best_reg_model}")
print(f"测试集R²分数: {best_reg_r2:.4f}")
print("\n所有模型性能排序:")
regression_sorted = regression_df.sort_values('R²分数', ascending=False)
for i, row in regression_sorted.iterrows():
    print(f"  {i + 1}. {row['模型']}: R²={row['R²分数']:.4f}, MAE={row['平均绝对误差(MAE)']:.2f}")

print("\n四、聚类任务总结（风格分类）")
print("-" * 40)
print(f"聚类数量: {k}")
print(f"聚类特征: {', '.join(clustering_features)}")
print("\n聚类分布:")
for cluster_id in range(k):
    count = cluster_counts[cluster_id]
    percentage = count / len(df_clean) * 100
    print(f"  聚类{cluster_id}: {count}个样本 ({percentage:.1f}%)")

print("\n五、模型局限性分析")
print("-" * 40)
print("1. 数据局限性:")
print("   - 仅使用历史价格和技术指标，未考虑基本面因素")
print("   - 未考虑市场情绪、新闻事件等外部因素")
print("   - 单只股票数据，未考虑板块和行业效应")
print("\n2. 模型局限性:")
print("   - 股票市场具有高度随机性，预测难度大")
print("   - 过拟合风险：在历史数据上表现好不代表未来表现好")
print("   - 未考虑交易成本、滑点等实际交易因素")
print("\n3. 改进方向:")
print("   - 加入更多特征：基本面数据、新闻情感、宏观经济指标")
print("   - 使用更复杂模型：LSTM、Transformer等深度学习模型")
print("   - 多股票联合分析：考虑板块轮动和市场联动效应")
print("   - 实时数据更新：建立在线学习系统")

print("\n项目代码执行完成！")