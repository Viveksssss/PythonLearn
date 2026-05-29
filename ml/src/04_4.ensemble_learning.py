'''
    XGBoost 极限梯度提升（eXtreme Gradient Boosting）

一、基本定义
===============================================================================
XGBoost 是基于加法模型的集成学习方法，通过迭代训练一系列弱学习器
（通常是 CART 决策树），逐步修正前一个模型的预测误差。
其本质是将多个弱分类器组合成一个强分类器。

核心思想：最小化训练数据的目标函数


二、目标函数（完整形式）
===============================================================================
目标函数 = 训练损失 + 正则化项

数学表达式：
    Obj = Σ(i=1 to N) L(yi, y_hat_i) + Σ(k=1 to K) Ω(fk)
        = ....
        = -1/2 Σ(1,T)(Gi^2 / (Hi+λ) ) + γT
其中：
    - L：损失函数，衡量预测值 y_hat_i 与真实标签 yi 的差距
    - Ω(fk)：第 k 棵树的复杂度惩罚项
    - N：样本总数
    - K：树的总数量
    - Gi = Σ(i∈Ij) gi 所有样本的一阶导之和
    - Hi = Σ(i∈Ij) hi 所有样本的二阶导之和
设计思想：
    在损失函数中加入正则化项Ω，以提高对未知测试数据的泛化能力，
    在预测准确性和模型简单性之间取得平衡。


三、正则化项 Ω(f) 的定义
===============================================================================
对于单棵树 f，其复杂度定义为：

    Ω(f) = γ * T + (1/2) * λ * Σ(j=1 to T) wj^2

其中：
    - T：当前树中叶子节点的数量
    - wj：第 j 个叶子节点的权重（即该叶子的预测值）
    - γ：叶子数量的惩罚系数（γ 越大，树越简单，起到剪枝作用）
    - λ：叶子权重的 L2 正则化系数（防止权重过大）

多棵树的正则化项为各棵树之和：
    Σ(k=1 to K) Ω(fk) = Ω(f1) + Ω(f2) + ... + Ω(fK)
    =Σ(K=1 to K-1) Ω(fk) + Ω(ft)


四、训练流程中的关键公式
===============================================================================

4.1 梯度和二阶梯度
    在第 t 轮迭代中，对每个样本 i 计算：
        一阶梯度：gi = ∂L(yi, y_hat_i^(t-1)) / ∂y_hat_i^(t-1)
        二阶梯度：hi = ∂²L(yi, y_hat_i^(t-1)) / ∂(y_hat_i^(t-1))²
    （XGBoost 使用二阶泰勒展开近似损失函数，这是其核心创新）

4.2 叶子节点最优权重
    对于某个叶子节点 j，设其上样本集合为 Ij，则：
        Gj = Σ(i∈Ij) gi
        Hj = Σ(i∈Ij) hi
        最优权重：wj* = -Gj / (Hj + λ)

4.3 分裂增益
    当考虑将某个叶子分裂为左子节点 L 和右子节点 R 时：
        Gain = 0.5 * [ GL²/(HL+λ) + GR²/(HR+λ) - (GL+GR)²/(HL+HR+λ) ] - γ
    仅当 Gain > 0 时才执行分裂，γ 作为剪枝阈值。

    1. 对树中的每个叶子结点尝试进行分裂
    2. 计算分裂前 - 分裂后的分数：
        如果 gain > 0，则分裂之后树的损失更小，会考虑此次分裂
        如果 gain < 0，说明分裂后的分数比分裂前的分数大，此时不建议分裂
    3. 当触发以下条件时停止分裂：
        1.达到最大深度
        2. 叶子结点数量低于某个阈值
        3. 所有的结点在分裂不能降低损失
        4. 等等...


五、整体算法流程
===============================================================================
1. 初始化：y_hat_i^(0) = 0（或常数）

2. for t = 1 to K：
   a. 计算每个样本的一阶梯度 gi 和二阶梯度 hi
   b. 基于增益公式构建第 t 棵树（贪心地选择最佳分裂点）
   c. 计算每个叶子节点的最优权重 wj*
   d. 更新预测值：y_hat_i^(t) = y_hat_i^(t-1) + η * ft(xi)
      （η 为学习率，控制每棵树的贡献）
   e. 检查收敛条件，若目标函数不再下降则提前停止

3. 输出最终模型：y_hat = Σ(k=1 to K) fk(x)


六、关键参数速查
===============================================================================
| 参数 | 含义 | 作用 |
|------|------|------|
| η    | 学习率 | 缩小每棵树的贡献，配合增加树数量防过拟合 |
| γ    | 叶子数惩罚 | 增益小于γ时不分裂，控制树复杂度 |
| λ    | L2正则 | 对叶子权重做岭回归，防过拟合 |
| max_depth | 树最大深度 | 限制树的生长 |
| subsample | 行采样比例 | 每棵树随机采样部分数据，增加随机性 |
| colsample_bytree | 列采样比例 | 每棵树随机采样部分特征 |



它要解决什么问题？
传统GBDT只告诉你"往哪走"（一阶梯度），但不知道"走多快"。XGBoost连曲率都算出来了（二阶梯度），所以每一步都更精准。

它是怎么做的？
每棵树拟合的是上一轮的"残差梯度"，而不是原始标签。分裂时，它不是比谁分得"更纯"，而是比谁让目标函数下降更多。目标函数 = 误差 + 复杂度惩罚。所以树不是越茂盛越好——叶子太多会被扣分。

一句话总结：
用二阶梯度加速收敛，用正则化防过拟合，用增益决定分裂。三个公式贯穿始终：梯度g、权重w* = -G/(H+λ)、增益Gain。

pip install xgboost
'''

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from collections import Counter
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

def get_data():
    data = pd.read_csv("./data/红酒品质分类.csv")
    # data.info()

    x = data.iloc[:,:-1]
    y = data.iloc[:,-1] - 3
    # print(Counter(y))
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    pd.concat([x_train,y_train],axis=1).to_csv('./data/wine1.csv',index=False)
    pd.concat([x_test,y_test],axis=1).to_csv('./data/wine2.csv',index=False)

def train_data():
    train_data = pd.read_csv("./data/wine1.csv")
    test_data = pd.read_csv("./data/wine2.csv")

    x_train = train_data.iloc[:,:-1]
    y_train = train_data.iloc[:,-1]
    x_test = test_data.iloc[:,:-1]
    y_test = test_data.iloc[:,-1]

    # print(x_train.shape, y_train.shape)
    # print(x_test.shape, y_test.shape)

    # xgboost 模型
    model = xgb.XGBClassifier(
        max_depth=5,  # 树的最大深度
        learning_rate=0.1,  # 学习率
        n_estimators=100,  # 树的数量
        objective='multi:softmax',  # 多分类问题
        # num_class=3,  # 类别数
        random_state=23,  # 随机种子
        reg_alpha=0.1,  # L1 正则化
        reg_lambda=1.0,  # L2 正则化
    )


    # model.fit(x_train, y_train,sample_weight=None)
    # joblib.dump(model, './models/xgboost.pkl')

    params = {
        'max_depth': [2,3,4,5,6],
        'learning_rate': [0.001,0.002,0.003,0.1,0.2,0.3,1],
        'n_estimators': [50,100,150],
        'objective': ['multi:softmax'],
    }


    skf = StratifiedKFold(n_splits=5, random_state=23, shuffle=True)

    sample_weight = compute_sample_weight(class_weight='balanced', y=y_train)
    model = GridSearchCV(model, params, cv=skf, scoring='accuracy',n_jobs=-1).fit(x_train, y_train,sample_weight=sample_weight)

    joblib.dump(model, './models/xgboost.pkl')

def predict_data():
    model = joblib.load('./models/xgboost.pkl')
    test_data = pd.read_csv("./data/wine2.csv")
    x_test = test_data.iloc[:,:-1]
    y_test = test_data.iloc[:,-1]

    print(f"score：{accuracy_score(y_test, model.predict(x_test))}")
    print(f'report：{classification_report(y_test, model.predict(x_test))}')
    print(f'best_params:：{model.best_params_}')
# def
if __name__ == '__main__':
    train_data()
    predict_data()
