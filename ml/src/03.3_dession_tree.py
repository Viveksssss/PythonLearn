'''
    决策树既可以用于分类也可以用于回归。
        用于回归和线性回归的区别：
            1.模型结构不同：
                决策树回归：通过不断划分特征空间形成树状结构，在每个叶子节点输出一个常数值（通常是该区域样本的目标变量均值）。
                线性回归：假设目标变量与特征之间是线性关系，形成一条直线或多维空间中的超平面。
            2.异常值敏感程度：
                决策树回归：对异常值不敏感，异常值对回归系数的影响较小。
                线性回归：对异常值敏感，会全力拟合所有点
            3.过拟合程度：
                决策树回归：很容易过拟合（尤其是深的树）
                    需要控制树的深度或最小样本分割数等参数来防止过拟合。常用于集成学习（随机森林、GBDT 等）的基础基学习器
                线性回归：更简单，一般不容易过拟合
            4.预测性能：
                决策树回归：在处理非线性关系和复杂特征交互时表现较好，但可能需要更多的特征工程。
                线性回归：在处理线性关系和简单特征交互时表现较好，但可能无法很好地处理非线性关系和复杂特征交互。
            决策树回归更加灵活，能捕捉复杂的模式但不太稳定；
            线性回归简洁高效但对数据规律有强假设。
'''

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


def main():
    x = np.array(list(range(1,11))).reshape(-1,1)
    y = np.array([5.56,5.70,5.91,6.40,6.80,7.05,8.90,8.70,9.00,9.05])

    model1 = DecisionTreeRegressor(max_depth=1)
    model2 = DecisionTreeRegressor(max_depth=3)
    model3 = LinearRegression()

    model1.fit(x,y)
    model2.fit(x,y)
    model3.fit(x,y)

    x_test = np.arange(0.0,10.0,0.01).reshape(-1,1)
    y_pred1 = model1.predict(x_test)
    y_pred2 = model2.predict(x_test)
    y_pred3 = model3.predict(x_test)

    plt.figure(figsize=(10,6),dpi=100)
    plt.scatter(x,y,color='r')

    plt.plot(x_test,y_pred1,color='g')
    plt.plot(x_test,y_pred2,color='b')
    plt.plot(x_test,y_pred3,color='y')

    plt.legend()
    plt.tight_layout()
    plt.show()

def main2():
    # 1. 生成虚拟数据集
    np.random.seed(42)
    X = np.sort(5 * np.random.rand(100, 1), axis=0)  # 特征: [0, 5) 的随机数
    y = np.sin(X).ravel() + np.random.normal(0, 0.2, X.shape[0])  # 加噪音的目标值

    # 2. 决策树回归手动实现
    class DecisionTreeRegressor:
        def __init__(self, min_samples_split=10, max_depth=5):
            self.min_samples_split = min_samples_split
            self.max_depth = max_depth
            self.tree = None

        def fit(self, X, y):
            def split(X, y, feature_index, threshold):
                left_mask = X[:, feature_index] <= threshold
                right_mask = ~left_mask
                return (X[left_mask], y[left_mask]), (X[right_mask], y[right_mask])

            def find_best_split(X, y):
                best_feature, best_threshold, best_loss = None, None, float('inf')
                for feature_index in range(X.shape[1]):
                    thresholds = np.unique(X[:, feature_index])
                    for threshold in thresholds:
                        (X_left, y_left), (X_right, y_right) = split(X, y, feature_index, threshold)
                        if len(y_left) < self.min_samples_split or len(y_right) < self.min_samples_split:
                            continue
                        left_mean, right_mean = np.mean(y_left), np.mean(y_right)
                        loss = np.sum((y_left - left_mean)**2) + np.sum((y_right - right_mean)**2)
                        if loss < best_loss:
                            best_feature, best_threshold, best_loss = feature_index, threshold, loss
                return best_feature, best_threshold

            def grow_tree(X, y, depth):
                if depth >= self.max_depth or len(y) < self.min_samples_split:
                    return np.mean(y)
                feature_index, threshold = find_best_split(X, y)
                if feature_index is None:
                    return np.mean(y)
                (X_left, y_left), (X_right, y_right) = split(X, y, feature_index, threshold)
                return {
                    'feature_index': feature_index,
                    'threshold': threshold,
                    'left': grow_tree(X_left, y_left, depth + 1),
                    'right': grow_tree(X_right, y_right, depth + 1),
                }

            self.tree = grow_tree(X, y, 0)

        def predict_single(self, x, tree):
            if not isinstance(tree, dict):
                return tree
            feature_index = tree['feature_index']
            threshold = tree['threshold']
            if x[feature_index] <= threshold:
                return self.predict_single(x, tree['left'])
            else:
                return self.predict_single(x, tree['right'])

        def predict(self, X):
            return np.array([self.predict_single(x, self.tree) for x in X])

    # 3. 训练模型
    tree = DecisionTreeRegressor(min_samples_split=5, max_depth=4)
    tree.fit(X, y)
    y_pred = tree.predict(X)

    # 4. 可视化分析
    plt.figure(figsize=(16, 12))

    # 图1: 数据分布与预测值
    plt.subplot(2, 2, 1)
    plt.scatter(X, y, color="blue", label="True Values")
    plt.plot(X, y_pred, color="red", label="Predicted Values", linewidth=2)
    plt.title("Data Distribution and Predictions")
    plt.xlabel("Feature X")
    plt.ylabel("Target Value y")
    plt.legend()

    # 图2: 残差分布
    plt.subplot(2, 2, 2)
    residuals = y - y_pred
    plt.hist(residuals, bins=20, color="orange", edgecolor="black")
    plt.title("Residual Distribution")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")

    # 图3: 决策树分割示意图
    plt.subplot(2, 2, 3)
    plt.scatter(X, y, color="blue", label="True Values")
    plt.plot(X, y_pred, color="red", linewidth=2)
    plt.axvline(x=tree.tree['threshold'], color="green", linestyle="--", label="Split Point")
    plt.title("Decision Tree Split Visualization")
    plt.xlabel("Feature X")
    plt.ylabel("Target Value y")
    plt.legend()

    # 图4: 深度对拟合效果的影响
    max_depths = [1, 2, 3, 4, 5]
    mse_list = []
    for depth in max_depths:
        tree = DecisionTreeRegressor(min_samples_split=5, max_depth=depth)
        tree.fit(X, y)
        y_pred = tree.predict(X)
        mse = np.mean((y - y_pred)**2)
        mse_list.append(mse)

    plt.subplot(2, 2, 4)
    plt.plot(max_depths, mse_list, marker="o", color="purple")
    plt.title("Effect of Depth on Fitting")
    plt.xlabel("Max Tree Depth")
    plt.ylabel("Mean Squared Error (MSE)")

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main2()