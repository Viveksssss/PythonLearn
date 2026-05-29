from sklearn.linear_model import LinearRegression,SGDRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, root_mean_squared_error, accuracy_score
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

import pandas as pd

# 欠拟合
def train():
    np.random.seed(42)

    X = np.random.uniform(-3,3,100)
    Y = X * 0.5 + X**2 +3 + np.random.normal(0,1,100)
    X = X.reshape(-1,1)

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    ss = StandardScaler()
    X_train = ss.fit_transform(X_train)
    X_test = ss.transform(X_test)

    model = LinearRegression()
    model.fit(X_train, Y_train)

    y_pred = model.predict(X_test)

    print(f"mean_squared_error: {mean_squared_error(Y_test, y_pred)}")
    print(f'right rate:{model.score(X_test, Y_test)}')

    plt.scatter(X_test, Y_test, color='blue')
    plt.scatter(X_test, y_pred, color='black')
    plt.plot(X_test, y_pred, color='red')
    plt.tight_layout()
    plt.show()


# 正好拟合
def train2():
    np.random.seed(42)

    X = np.random.uniform(-3,3,100)
    Y = X * 0.5 + X**2 +3 + np.random.normal(0,1,100)
    X = X.reshape(-1,1)
    X2 = np.hstack([X,X**2])

    model = LinearRegression()
    model.fit(X2, Y)

    y_pred = model.predict(X2)

    X_flat = X.ravel()
    xx = np.argsort(X_flat)

    plt.scatter(X, Y, color='blue')
    plt.plot(X[xx],y_pred[xx], color='red')
    plt.tight_layout()
    plt.show()

# 过拟合
def train3():
    '''
        虽然输入形式不同，但指向的是同一个目标值Y。
            X → Y      (原始特征 → 目标值)
            X2 → Y     (多项式特征 → 目标值)

            样本编号	原始特征 X	多项式特征 X2	        目标值 Y
            0	     -0.75	[-0.75, 0.56, -0.42, ...]	 3.30
            1	      2.70	[2.70, 7.31, 19.77, ...]     11.45
            2	      1.39	[1.39, 1.94, 2.70, ...]	     5.55

        第0行的 X 和 X2 描述的是同一个样本
        第0行的预测值 ŷ 对应的是这个样本
        所以可以用 (X[0], ŷ[0]) 画点

        想象你去考试:
            X = 你的名字
            X2 = 你的学号、准考证号、身份证号（多种标识）
            Y = 你的考试成绩
    :return:
    '''
    np.random.seed(42)

    X = np.random.uniform(-3,3,1000)
    Y = X * 0.5 + X**2 +3 + np.random.normal(0,1,1000)
    X = X.reshape(-1,1)
    X2 = np.hstack([X,X**2,X**3, X**4, X**5, X**6, X**7, X**8, X**9,X**10])

    model = LinearRegression()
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
    # train()
    # train2()
    train3()


