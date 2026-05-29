'''

集成学习 = 多个模型的智慧 + 有效的组合策略

    集成学习是一种通过将多个学习器（基模型）组合起来构建更强预测模型的技术。
    单个弱学习器 + 单个弱学习器 + ... + 单个弱学习器 → 强学习器
    核心思想：三个关键词：
        1. 多样性（Diversity） - 基学习器之间要有差异
        2. 结合（Combination） - 通过投票/平均等方式整合结果
        3. 泛化（Generalization） - 集成后效果优于单一模型

    统计原理假设有 k 个独立的基模型，每个模型的错误率为 ε：
    • 集成模型错误率 ≈ ε / k
    • 即通过聚合多个模型降低整体误差偏差 - 方差分解╭
    测试误差 = 偏差² + 方差 + 噪声

• Ensemble Model - 集成模型
• Bagging - 聚合/装袋法 (Bootstrap Aggregating)
• Boosting - 提升法
• Stacking - 堆叠法
• Voting Classifier - 投票分类器
• Weighted Ensemble - 加权集成
• Random Forest - 随机森林
• Gradient Boosting - 梯度提升
• AdaBoost - Adaptive Boosting (自适应增强)


三种思想
维度	            Bagging	            Boosting	        Stacking
训练方式	        并行独立训练	        串行依赖训练	        分层训练（先基后元）
基学习器类型	    通常是同质	        通常是同质	        异质（不同类型）
主要作用	        降低方差	            降低偏差	            学习组合策略
对基学习器要求	强学习器	            弱学习器（略好于随机）	多样性强学习器
过拟合风险	    较低	                中等  （学习率控制）	较高（需交叉验证）
计算效率	        高（可并行）	        低（需串行）	        中（训练多模型）
解释性	        中等（可特征重要性）	中等	                较低
代表算法	        随机森林	            XGBoost, LightGBM	StackingClassifier

┌─────────────┬───────────┬────────────┐
│    方法     │  降低偏差  │  降低方差   │
├─────────────┼───────────┼────────────┤
│ Bagging     │    一般    │    ✓ 显著   │
│ Boosting    │    ✓ 显著  │    一般     │
│ Stacking    │   两者兼顾 │   两者兼顾   │
└─────────────┴───────────┴────────────┘


'''

from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV


def main():
    data = pd.read_csv("../data/train.csv")
    x = data[["Pclass","Sex","Age"]].copy()
    y = data["Survived"].copy()

    x['Age'] = x['Age'].fillna(x['Age'].mean())
    x = pd.get_dummies(x,drop_first=True)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # 单一决策树
    clf = DecisionTreeClassifier()
    clf.fit(x_train, y_train)

    y_pred = clf.predict(x_test)
    print("DecisionTree Accuracy:", accuracy_score(y_test, y_pred))

    # 随机森林
    rf = RandomForestClassifier(n_estimators=1000,max_depth=None,random_state=22,min_impurity_decrease=0)
    rf.fit(x_train, y_train)
    y_pred = rf.predict(x_test)
    print("Random Forest Accuracy:", accuracy_score(y_test, y_pred))

    # 网格搜索
    rf2 = RandomForestClassifier(random_state=42)
    params = {
        'n_estimators': [50,100,150],      # 减少搜索范围，加快速度
        'max_depth': [3,4,5,6,7,8,9,10],          # None 表示不限制
        'min_samples_split': [2, 5, 10,20,50]      # 增加正则化参数
    }
    gs_estimator = GridSearchCV(rf2,param_grid = params,cv=3,n_jobs=-1)
    gs_estimator.fit(x_train,y_train)
    print(gs_estimator.best_params_)
    print(gs_estimator.best_score_)
    y_pred = gs_estimator.predict(x_test)
    print("Random Forest Accuracy:", accuracy_score(y_test, y_pred))

if __name__ == '__main__':
    main()