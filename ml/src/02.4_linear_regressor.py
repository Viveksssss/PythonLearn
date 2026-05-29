from sklearn.linear_model import LinearRegression,SGDRegressor,Lasso,Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, root_mean_squared_error, accuracy_score
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler


# lasso
def train1():

    np.random.seed(42)

    X = np.random.uniform(-3,3,100)
    Y = X * 0.5 + X**2 +3 + np.random.normal(0,1,100)
    X = X.reshape(-1,1)
    X2 = np.hstack([X,X**2,X**3, X**4, X**5, X**6, X**7, X**8, X**9,X**10])

    model = Lasso(alpha=0.1,max_iter=10000,random_state=42)
    # model = LinearRegression()
    model.fit(X2, Y)

    print(X2)

    y_pred = model.predict(X2)
    print(y_pred)

    X_flat = X.ravel()
    xx = np.argsort(X_flat)

    plt.scatter(X, Y, color='blue')
    plt.plot(X[xx],y_pred[xx], color='red')
    plt.tight_layout()
    plt.show()

# 邻回归
def train2():
    '''
        系数 = 权重

        X   = 3
        X²  = 9
        X³  = 27
        X⁴  = 81
        ...
        X¹⁰ = 59049

        如果真实规律是 Y = X²（忽略其他项）
        为了让模型预测正确：
        只用 X²：系数 = 1，贡献 = 1×9 = 9 ✅
        用 X¹⁰：需要系数 = 9/59049 = 0.00015
        发现了吗？
        X²需要系数1
        X¹⁰只需要系数0.00015
        结论：高次项的数值越大，需要的系数就越小！

        X:     权重 1.5   ← 数值小，需要大系数
        X²:    权重 0.8   ← 数值中等，需要中等系数
        X³:    权重 0.2   ← 数值大，需要小系数
        ...
        X¹⁰:   权重 0.0001 ← 数值巨大，需要极小系数

        这不是X比X²重要！
        只是X的数值小，所以需要大系数
        X¹⁰的数值大，所以只需要小系数
    '''
    np.random.seed(42)

    X = np.random.uniform(-3,3,100)
    Y = X * 0.5 + X**2 +3 + np.random.normal(0,1,100)
    X = X.reshape(-1,1)
    X2 = np.hstack([X,X**2,X**3, X**4, X**5, X**6, X**7, X**8, X**9,X**10])

    model =Ridge(alpha=10,max_iter=100000,random_state=42)
    # model = LinearRegression()
    model.fit(X2, Y)

    print(X2)

    y_pred = model.predict(X2)
    print(y_pred)

    X_flat = X.ravel()
    xx = np.argsort(X_flat)

    plt.scatter(X, Y, color='blue')
    plt.plot(X[xx],y_pred[xx], color='red')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    train2()