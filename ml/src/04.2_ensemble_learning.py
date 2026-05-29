'''
    AdaBoost自适应提升
    传统的AdaBoost只能做二分类：当标签超过2种情况需要剪裁,学习率是 AdaBoost 原始论文中没有的概念，它是后来在实际应用中加入的改进,也是一种正则化手段。

    αt = 1/2 * ln((1 - εt) / εt)
    Dt+1(x) = Dt(x) / Zt *
    {
        exp(-αt * yt * ht(x)) if yt * ht(x) > 0
        exp(αt * yt * ht(x)) if yt * ht(x) <= 0
    }

    αt是第t个弱分类器的模型权重，ε是第t个弱学习器的错误率
    Dt(x)是样本权重

    例子：构建弱分类器
    x   1        2       3         4       5       6       7       8       9       10
    w   0.1      0.1     0.1      0.1      0.1    0.1      0.1    0.1     0.1      0.1
    y   1        1        1       -1       -1       -1       1       1       1       -1

    1. 还是按照以前的找分裂点，寻找最小的错误率，以3.5为分裂点，错误样本为3个，错误率最低为0.3。
    2. 计算此时模型的权重为1/2 * ln((1 - 0.3) / 0.3) = 0.4236
    3. 更新样本权重：
        正确样本为七个，根据计算公式变化系数为exp(-0.4236 * 1 * 1) = 0.67032
        错误样本为三个，根据计算公式变化系数为exp(0.4236 * 1 * -1) = 1.813
        更新后的样本权重为：
            旧的权重*变化系数：
                正确样本：0.67032 * 0.1 = 0.067032
                错误样本：1.813 * 0.1 = 0.1813
            归一化值Zt = 7*0.067032 + *30.1813 = 1.013124
            最终权重：
                正确样本：0.067032 / 1.0131243 = 0.09
                错误样本：0.1813 / 1.013124 = 0.17

    4. 重复以上步骤，直到错误率为0或者达到最大迭代次数（构建第t个弱分类器）。

    可以看到，经过一次计算调整之后，正确样本的权重降低，错误样本的权重提高了。

'''

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from sklearn.ensemble import AdaBoostClassifier

data = pd.read_csv('../data/wine0501.csv')
# data.info()
# print(data['Class label'].unique()) # adaboost只能做二分类，所以需要剪裁

data = data[data['Class label'] != 3]
data.info()

X = data[['Alcohol', 'Hue']]
Y = data['Class label']
# print(Y.sample(n=20))

le = LabelEncoder()
Y = le.fit_transform(Y)
# print(Y)

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2,stratify=Y ,random_state=0)

estimator = DecisionTreeClassifier(max_depth = 2 ,max_features=1)
# estimator.fit(x_train, y_train)
# print(classification_report(y_test, estimator.predict(x_test)))

print('*'*64)

estimators = AdaBoostClassifier(estimator=estimator, n_estimators=500, learning_rate=0.1, random_state=0)
estimators.fit(x_train, y_train)
print(classification_report(y_test, estimators.predict(x_test)))

print(estimators.score(x_test, y_test))
print(f"实际使用的弱学习器数量：{len(estimators.estimators_)}")
print(f"设置的n_estimators：{estimators.n_estimators}")