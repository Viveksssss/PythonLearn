import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import classification_report


data = pd.read_csv('../data/churn.csv')
data.info()
# data = pd.get_dummies(data,drop_first=True)
# data.drop(['customerID'],axis=1,inplace=True)
# data.drop(['Churn_No', 'gender_Male'],axis=1,inplace=True)

data.replace({'Yes':1,'No':0},inplace=True)
data.replace({"Male":1,"Female":0},inplace=True)


data.rename(columns={'Churn':'flag'},inplace=True)

data["flag"] = data["flag"].astype(int)
x = data.drop('flag',axis=1)
y = data['flag']

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=242)
transfer = StandardScaler()
x_train = transfer.fit_transform(x_train)
x_test = transfer.transform(x_test)
model = LogisticRegression(max_iter=1000)#逻辑回归

model.fit(x_train,y_train)
print(f"实际迭代次数: {model.n_iter_}")
my_pred = model.predict(x_test)
print(my_pred)
print('预测结果-->',accuracy_score(y_test, my_pred))
my_score = model.score(x_test, y_test)
print('my_score-->',my_score)
# 计算AUC值
my_roc_auc_score = roc_auc_score(y_test, my_pred)
print('my_roc_auc_score-->', my_roc_auc_score)
result = classification_report(y_test, my_pred,target_names=['No','Yes'])
print(result)

# sns.pointplot(data=data,y='flag',x='Contract_Month')
# plt.show()


# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.linear_model import LogisticRegression
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
# from sklearn.feature_selection import SelectKBest, f_classif
#
# # 读取数据
# from io import StringIO
#
# data_text = """Churn,gender,Partner_att,Dependents_att,landline,internet_att,internet_other,StreamingTV,StreamingMovies,Contract_Month,Contract_1YR,PaymentBank,PaymentCreditcard,PaymentElectronic,MonthlyCharges,TotalCharges
# No,Female,1,0,0,1,0,0,0,1,0,0,0,1,29.85,29.85
# No,Male,0,0,1,1,0,0,0,0,1,0,0,0,56.95,1889.5
# Yes,Male,0,0,1,1,0,0,0,1,0,0,0,0,53.85,108.15
# No,Male,0,0,0,1,0,0,0,0,1,1,0,0,42.3,1840.75
# Yes,Female,0,0,1,0,1,0,0,1,0,0,0,1,70.7,151.65
# Yes,Female,0,0,1,0,1,1,1,1,0,0,0,1,99.65,820.5
# No,Male,0,1,1,0,1,1,0,1,0,0,1,0,89.1,1949.4
# No,Female,0,0,0,1,0,0,0,1,0,0,0,0,29.75,301.9
# Yes,Female,1,0,1,0,1,1,1,1,0,0,0,1,104.8,3046.05
# No,Male,0,1,1,1,0,0,0,0,1,1,0,0,56.15,3487.95
# No,Male,1,1,1,1,0,0,0,1,0,0,0,0,49.95,587.45
# No,Male,0,0,1,0,0,0,0,0,0,0,1,0,18.95,326.8
# No,Male,1,0,1,0,1,1,1,0,1,0,1,0,100.35,5681.1
# Yes,Male,0,0,1,0,1,1,1,1,0,1,0,0,103.7,5036.3
# No,Male,0,0,1,0,1,1,1,1,0,0,0,1,105.5,2686.05
# No,Female,1,1,1,0,1,1,1,0,0,0,1,0,113.25,7895.15
# No,Female,0,0,1,0,0,0,0,0,1,0,0,0,20.65,1022.95
# No,Male,0,1,1,0,1,1,1,0,0,1,0,0,106.7,7382.25
# Yes,Female,1,1,1,1,0,0,0,1,0,0,1,0,55.2,528.35
# No,Female,0,0,1,0,1,0,1,1,0,0,0,1,90.05,1862.9
# Yes,Male,0,0,0,1,0,0,1,1,0,0,0,1,39.65,39.65
# No,Male,1,0,1,0,0,0,0,0,1,1,0,0,19.8,202.25
# Yes,Male,0,0,1,0,0,0,0,1,0,0,0,0,20.15,20.15"""
#
# # 读取数据
# df = pd.read_csv(StringIO(data_text))
#
# # 数据预处理
# df['Churn'] = (df['Churn'] == 'Yes').astype(int)
# df['gender'] = (df['gender'] == 'Male').astype(int)
#
# print("="*60)
# print("客户流失逻辑回归分析")
# print("="*60)
#
# print(f"\n数据集概况：")
# print(f"总样本数：{len(df)}")
# print(f"流失客户数：{df['Churn'].sum()}")
# print(f"未流失客户数：{len(df) - df['Churn'].sum()}")
# print(f"流失率：{df['Churn'].mean():.2%}")
#
# print(f"\n特征列表：")
# for col in df.columns:
#     if col != 'Churn':
#         print(f"  - {col}")
#
# # 定义特征和目标
# X = df.drop('Churn', axis=1)
# y = df['Churn']
#
# # 划分训练集和测试集
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.3, random_state=42, stratify=y
# )
#
# print(f"\n数据划分：")
# print(f"训练集样本数：{len(X_train)}")
# print(f"测试集样本数：{len(X_test)}")
#
# # 标准化数值特征
# scaler = StandardScaler()
# numeric_cols = ['MonthlyCharges', 'TotalCharges']
#
# X_train_scaled = X_train.copy()
# X_test_scaled = X_test.copy()
#
# X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
# X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
#
# # 训练逻辑回归模型
# lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
# lr.fit(X_train_scaled, y_train)
#
# # 预测
# y_pred = lr.predict(X_test_scaled)
# y_pred_proba = lr.predict_proba(X_test_scaled)[:, 1]
#
# print("\n" + "="*60)
# print("模型评估结果")
# print("="*60)
#
# print(f"\n准确率 (Accuracy): {accuracy_score(y_test, y_pred):.4f}")
# print(f"AUC (ROC曲线下面积): {roc_auc_score(y_test, y_pred_proba):.4f}")
#
# print("\n分类报告：")
# print(classification_report(y_test, y_pred, target_names=['未流失', '流失']))
#
# print("\n混淆矩阵：")
# cm = confusion_matrix(y_test, y_pred)
# print("           预测未流失  预测流失")
# print(f"实际未流失      {cm[0,0]:3d}        {cm[0,1]:3d}")
# print(f"实际流失        {cm[1,0]:3d}        {cm[1,1]:3d}")
#
# # 特征重要性分析
# print("\n" + "="*60)
# print("特征重要性分析")
# print("="*60)
#
# # 获取特征系数
# feature_importance = pd.DataFrame({
#     '特征': X.columns,
#     '系数': lr.coef_[0],
#     '系数绝对值': np.abs(lr.coef_[0])
# }).sort_values('系数绝对值', ascending=False)
#
# print("\n特征系数（数值越大影响越大，正负表示方向）：")
# print(feature_importance.to_string(index=False))
#
# # 特征选择 - 使用ANOVA F值
# selector = SelectKBest(f_classif, k='all')
# selector.fit(X_train_scaled, y_train)
#
# feature_scores = pd.DataFrame({
#     '特征': X.columns,
#     'F值': selector.scores_,
#     'p值': selector.pvalues_
# }).sort_values('F值', ascending=False)
#
# print("\n特征显著性排序（F值越大越显著）：")
# print(feature_scores.to_string(index=False))
#
# # 交叉验证
# print("\n" + "="*60)
# print("交叉验证结果")
# print("="*60)
#
# cv_scores = cross_val_score(lr, X_train_scaled, y_train, cv=5, scoring='accuracy')
# cv_auc = cross_val_score(lr, X_train_scaled, y_train, cv=5, scoring='roc_auc')
#
# print(f"5折交叉验证准确率: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
# print(f"5折交叉验证AUC: {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")
#
# # 分析关键特征的影响
# print("\n" + "="*60)
# print("关键特征影响分析")
# print("="*60)
#
# # 按合同类型分析流失率
# print("\n按合同类型分析：")
# contract_analysis = df.groupby('Contract_Month')['Churn'].agg(['count', 'mean'])
# contract_analysis.columns = ['客户数', '流失率']
# contract_analysis.index = ['非月付合同', '月付合同']
# print(contract_analysis)
#
# # 按总费用分段分析
# df['TotalCharges_Group'] = pd.qcut(df['TotalCharges'], q=4, labels=['低', '中低', '中高', '高'])
# print("\n按总费用分段分析：")
# charge_analysis = df.groupby('TotalCharges_Group')['Churn'].agg(['count', 'mean'])
# charge_analysis.columns = ['客户数', '流失率']
# print(charge_analysis)
#
# # 按性别分析
# print("\n按性别分析：")
# gender_analysis = df.groupby('gender')['Churn'].agg(['count', 'mean'])
# gender_analysis.columns = ['客户数', '流失率']
# gender_analysis.index = ['女性', '男性']
# print(gender_analysis)
#
# # 模型预测概率分布
# print("\n" + "="*60)
# print("模型预测概率分布")
# print("="*60)
#
# print(f"\n流失客户的平均预测概率: {y_pred_proba[y_test==1].mean():.4f}")
# print(f"未流失客户的平均预测概率: {y_pred_proba[y_test==0].mean():.4f}")
#
# # 输出预测结果详情
# print("\n测试集预测详情：")
# test_results = pd.DataFrame({
#     '实际值': y_test.values,
#     '预测值': y_pred,
#     '预测概率': y_pred_proba
# })
# print(test_results.to_string())