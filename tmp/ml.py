import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置matplotlib不显示窗口，只保存图片
plt.switch_backend('Agg')

print("=" * 60)
print("房价预测案例")
print("=" * 60)

# 1. 数据加载
print("\n1. 加载数据...")

# 生成模拟数据
print("使用模拟数据进行演示...")
from sklearn.datasets import make_regression

np.random.seed(42)
n_samples = 1000

# 创建特征
MedInc = np.random.exponential(3, n_samples)  # 收入中位数
HouseAge = np.random.uniform(1, 50, n_samples)  # 房龄
AveRooms = np.random.normal(5, 1, n_samples)  # 平均房间数
AveBedrms = np.random.normal(1, 0.3, n_samples)  # 平均卧室数
Population = np.random.exponential(1000, n_samples)  # 人口
AveOccup = np.random.exponential(3, n_samples)  # 平均入住率
Latitude = np.random.uniform(32, 42, n_samples)  # 纬度
Longitude = np.random.uniform(-124, -114, n_samples)  # 经度


# 生成房价（基于特征的非线性组合）
house_price = (MedInc * 0.5 +
               -HouseAge * 0.01 +
               AveRooms * 0.05 +
               -AveBedrms * 0.02 +
               -Population * 0.0001 +
               -AveOccup * 0.02)


# 添加噪声
house_price += np.random.normal(0, 0.2, n_samples)

# 确保房价为正
house_price = np.abs(house_price)
house_price = house_price / house_price.max() * 5

X = pd.DataFrame({
    'MedInc': MedInc,
    'HouseAge': HouseAge,
    'AveRooms': AveRooms,
    'AveBedrms': AveBedrms,
    'Population': Population,
    'AveOccup': AveOccup,
    'Latitude': Latitude,
    'Longitude': Longitude
})
y = pd.Series(house_price, name='MedHouseVal')

print(f"数据集大小: {X.shape}")
print(f"特征名称: {list(X.columns)}")

# 2. 数据探索
print("\n2. 数据探索...")
print("\n数据统计描述:")
print(X.describe().round(2))

print(f"\n目标变量统计:")
print(y.describe().round(2))

# 图1：特征与目标变量的散点图
print("\n生成图1：特征与房价关系图...")
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
axes = axes.ravel()

for i, col in enumerate(X.columns):
    axes[i].scatter(X[col], y, alpha=0.5, s=10)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('房价中位数')
    axes[i].set_title(f'{col} vs 房价')

plt.tight_layout()
plt.savefig('1_features_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ 已保存: 1_features_vs_price.png")

# 图2：特征相关性热力图
print("生成图2：特征相关性热力图...")
plt.figure(figsize=(10, 8))
correlation_matrix = X.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('特征相关性热力图')
plt.tight_layout()
plt.savefig('2_correlation_heatmap.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ 已保存: 2_correlation_heatmap.png")

# 3. 数据预处理
print("\n3. 数据预处理...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. 模型训练和评估
print("\n4. 模型训练和评估...")

models = {
    '线性回归': LinearRegression(),
    '岭回归': Ridge(alpha=1.0),
    'Lasso回归': Lasso(alpha=0.01),
    '随机森林': RandomForestRegressor(n_estimators=100, random_state=42),
    '梯度提升': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\n训练 {name}...")

    if name in ['线性回归', '岭回归', 'Lasso回归']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}

    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")

# 5. 结果比较
print("\n5. 模型性能比较:")
results_df = pd.DataFrame(results).T
print(results_df.round(4))

# 图3：模型性能对比
print("生成图3：模型性能对比...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

models_names = list(results.keys())
rmse_values = [results[name]['RMSE'] for name in models_names]
r2_values = [results[name]['R2'] for name in models_names]

axes[0].barh(models_names, rmse_values, color='steelblue')
axes[0].set_xlabel('RMSE')
axes[0].set_title('模型RMSE对比（越小越好）')
for i, v in enumerate(rmse_values):
    axes[0].text(v + 0.01, i, f'{v:.3f}', va='center')

axes[1].barh(models_names, r2_values, color='coral')
axes[1].set_xlabel('R²')
axes[1].set_title('模型R²对比（越大越好）')
for i, v in enumerate(r2_values):
    axes[1].text(v + 0.01, i, f'{v:.3f}', va='center')

plt.tight_layout()
plt.savefig('3_model_comparison.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ 已保存: 3_model_comparison.png")

# 6. 最佳模型详细分析
best_model = results_df['R2'].idxmax()
print(f"\n6. 最佳模型: {best_model}")

if best_model in ['线性回归', '岭回归', 'Lasso回归']:
    best_model_obj = models[best_model]
    y_pred_best = best_model_obj.predict(X_test_scaled)
else:
    best_model_obj = models[best_model]
    y_pred_best = best_model_obj.predict(X_test)

# 图4：最佳模型预测结果
print("生成图4：最佳模型预测结果...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_test, y_pred_best, alpha=0.5)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set_xlabel('真实房价')
axes[0].set_ylabel('预测房价')
axes[0].set_title(f'{best_model}: 预测值 vs 真实值\nR² = {results[best_model]["R2"]:.4f}')

residuals = y_test - y_pred_best
axes[1].scatter(y_pred_best, residuals, alpha=0.5)
axes[1].axhline(y=0, color='r', linestyle='--')
axes[1].set_xlabel('预测房价')
axes[1].set_ylabel('残差')
axes[1].set_title('残差图')

plt.tight_layout()
plt.savefig('4_best_model_predictions.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ 已保存: 4_best_model_predictions.png")

# 图5：残差分布直方图
print("生成图5：残差分布...")
plt.figure(figsize=(10, 6))
plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('残差')
plt.ylabel('频数')
plt.title(f'{best_model} - 残差分布直方图')
plt.axvline(x=0, color='r', linestyle='--', linewidth=2)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('5_residuals_distribution.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ 已保存: 5_residuals_distribution.png")

# 7. 特征重要性分析（针对树模型）
if best_model in ['随机森林', '梯度提升']:
    print(f"\n7. {best_model}特征重要性:")

    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model_obj.feature_importances_
    }).sort_values('importance', ascending=False)

    print(feature_importance)

    # 图6：特征重要性
    print("生成图6：特征重要性...")
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['feature'], feature_importance['importance'])
    plt.xlabel('重要性')
    plt.title(f'{best_model}特征重要性')
    plt.gca().invert_yaxis()
    for i, v in enumerate(feature_importance['importance']):
        plt.text(v + 0.01, i, f'{v:.3f}', va='center')
    plt.tight_layout()
    plt.savefig('6_feature_importance.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("✓ 已保存: 6_feature_importance.png")

# 8. 线性模型系数分析
if best_model in ['线性回归', '岭回归', 'Lasso回归']:
    print(f"\n7. {best_model}系数分析:")

    coefficients = pd.DataFrame({
        'feature': X.columns,
        'coefficient': best_model_obj.coef_
    }).sort_values('coefficient', key=abs, ascending=False)

    print(coefficients)

    # 图6：模型系数
    print("生成图6：模型系数...")
    plt.figure(figsize=(10, 6))
    colors = ['red' if x < 0 else 'green' for x in coefficients['coefficient']]
    plt.barh(coefficients['feature'], coefficients['coefficient'], color=colors)
    plt.xlabel('系数值')
    plt.title(f'{best_model} - 特征系数')
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    plt.gca().invert_yaxis()
    for i, v in enumerate(coefficients['coefficient']):
        plt.text(v + 0.01 if v > 0 else v - 0.05, i, f'{v:.3f}', va='center')
    plt.tight_layout()
    plt.savefig('6_model_coefficients.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("✓ 已保存: 6_model_coefficients.png")

# 9. 交叉验证结果
print("\n8. 交叉验证评估...")
if best_model in ['线性回归', '岭回归', 'Lasso回归']:
    cv_scores = cross_val_score(best_model_obj, X_train_scaled, y_train,
                                cv=5, scoring='r2')
else:
    cv_scores = cross_val_score(best_model_obj, X_train, y_train,
                                cv=5, scoring='r2')

print(f"5折交叉验证R²得分: {cv_scores}")
print(f"平均R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# 图7：交叉验证结果
print("生成图7：交叉验证结果...")
plt.figure(figsize=(10, 6))
plt.bar(range(1, 6), cv_scores, color='skyblue', edgecolor='black')
plt.axhline(y=cv_scores.mean(), color='red', linestyle='--', label=f'平均值: {cv_scores.mean():.3f}')
plt.xlabel('折数')
plt.ylabel('R²得分')
plt.title(f'{best_model} - 5折交叉验证结果')
plt.xticks(range(1, 6))
plt.legend()
plt.grid(True, alpha=0.3)
for i, v in enumerate(cv_scores):
    plt.text(i + 1, v + 0.01, f'{v:.3f}', ha='center')
plt.tight_layout()
plt.savefig('7_cross_validation.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ 已保存: 7_cross_validation.png")

# 10. 保存结果汇总
print("\n9. 保存结果汇总...")
with open('results_summary.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("房价预测案例 - 结果汇总\n")
    f.write("=" * 60 + "\n\n")

    f.write("数据集信息:\n")
    f.write(f"  样本数: {X.shape[0]}\n")
    f.write(f"  特征数: {X.shape[1]}\n")
    f.write(f"  特征名称: {', '.join(X.columns)}\n\n")

    f.write("模型性能对比:\n")
    f.write(results_df.round(4).to_string())
    f.write("\n\n")

    f.write(f"最佳模型: {best_model}\n")
    f.write(f"  R²得分: {results[best_model]['R2']:.4f}\n")
    f.write(f"  RMSE: {results[best_model]['RMSE']:.4f}\n")
    f.write(f"  MAE: {results[best_model]['MAE']:.4f}\n\n")

    f.write("交叉验证结果:\n")
    f.write(f"  5折R²得分: {cv_scores}\n")
    f.write(f"  平均R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})\n")

print("✓ 已保存: results_summary.txt")

print("\n" + "=" * 60)
print("案例分析完成！")
print("=" * 60)
print("\n生成的图片文件:")
print("  1_features_vs_price.png - 特征与房价关系图")
print("  2_correlation_heatmap.png - 特征相关性热力图")
print("  3_model_comparison.png - 模型性能对比")
print("  4_best_model_predictions.png - 最佳模型预测结果")
print("  5_residuals_distribution.png - 残差分布")
if best_model in ['随机森林', '梯度提升']:
    print("  6_feature_importance.png - 特征重要性")
elif best_model in ['线性回归', '岭回归', 'Lasso回归']:
    print("  6_model_coefficients.png - 模型系数")
print("  7_cross_validation.png - 交叉验证结果")
print("  results_summary.txt - 结果汇总")
print("=" * 60)