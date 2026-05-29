'''
线性回归介绍(Linear Regressor)：

概述/目的：
用线性公式 来描述 多个自变量(特征) 和 1个因变量(标签)之间 关系的，对其关系进行建模，基于特征 预测 标签。
线性回归属于：有监督学习，即：有特征，有标签，且标签是连续的。

分类：
一元线性回归：1个特征列 + 1个标签列
多元线性回归：多个特征列 + 1个标签列

公式：
一元线性回归：y=kx+b⟹wx+b

k: 数学中叫斜率，在机器学习中Weight(权重)，简称：w
b: 数学中叫截距，在机器学习中Bias(偏置)，简称：b

多元线性回归：

y=w1x1+w2x2+w3x3+⋯+wnx = w的转置 * x + b
'''

from sklearn.linear_model import LinearRegression,SGDRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score,root_mean_squared_error
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

import pandas as pd





def generate_california_housing_simulation(n_samples=20640, random_seed=42):
    """
    生成模拟的加州房价数据集
    数据分布参考真实数据的统计特征
    """
    np.random.seed(random_seed)

    # 1. 生成特征（模拟真实数据分布）

    # MedInc: 收入中位数（对数正态分布，范围 0.5-15）
    MedInc = np.random.lognormal(mean=2.0, sigma=0.5, size=n_samples)
    MedInc = np.clip(MedInc, 0.5, 15)


    # HouseAge: 房屋年龄（均匀分布，范围 1-52）
    HouseAge = np.random.uniform(1, 52, n_samples)

    # AveRooms: 平均房间数（对数正态，范围 1-20）
    AveRooms = np.random.lognormal(mean=1.5, sigma=0.4, size=n_samples)
    AveRooms = np.clip(AveRooms, 1, 20)

    # AveBedrms: 平均卧室数（与房间数相关）
    AveBedrms = AveRooms * np.random.uniform(0.1, 0.3, n_samples)
    AveBedrms = np.clip(AveBedrms, 0.5, 5)

    # Population: 人口（对数正态，范围 10-5000）
    Population = np.random.lognormal(mean=5.5, sigma=1.0, size = n_samples)
    Population = np.clip(Population, 10, 5000).astype(int)

    # AveOccup: 平均每户人数（对数正态，范围 1-10）
    AveOccup = np.random.lognormal(mean=1.0, sigma=0.4,size= n_samples)
    AveOccup = np.clip(AveOccup, 1, 10)

    # Latitude: 纬度（加州范围 32-42）
    Latitude = np.random.uniform(32, 42, n_samples)

    # Longitude: 经度（加州范围 -124 to -114）
    Longitude = np.random.uniform(-124, -114, n_samples)

    # 2. 生成目标值（房价），基于特征的线性组合 + 噪声
    # 真实的房价规律：收入影响最大，地理位置也有影响

    # 基础价格（万美元）
    base_price = 0.5

    # 各特征的影响系数
    price = (base_price +
             MedInc * 0.5 +  # 收入影响最大
             HouseAge * 0.005 +  # 老房子略贵
             AveRooms * 0.05 +  # 房间多贵
             AveBedrms * 0.03 +  # 卧室多贵
             -Population * 0.00002 +  # 人口多反而便宜
             -AveOccup * 0.01 +  # 拥挤便宜
             (Latitude - 37) * -0.1 +  # 南北差异
             (Longitude + 119) * 0.1)  # 东西差异

    # 添加地理位置影响的非线性因素（湾区、洛杉矶更贵）
    bay_area = (Latitude > 37.5) & (Latitude < 38.5) & (Longitude < -121) & (Longitude > -123)
    la_area = (Latitude > 33.5) & (Latitude < 34.5) & (Longitude > -119) & (Longitude < -117)
    price[bay_area] += 0.5
    price[la_area] += 0.3

    # 添加随机噪声（模拟真实世界的波动）
    noise = np.random.normal(0, 0.3, n_samples)
    price = price + noise

    # 限制房价范围（0.5-5，单位：10万美元）
    MedHouseVal = np.clip(price, 0.5, 5.0)

    # 3. 创建DataFrame
    df = pd.DataFrame({
        'MedInc': MedInc,
        'HouseAge': HouseAge,
        'AveRooms': AveRooms,
        'AveBedrms': AveBedrms,
        'Population': Population,
        'AveOccup': AveOccup,
        'Latitude': Latitude,
        'Longitude': Longitude,
        'MedHouseVal': MedHouseVal
    })

    return df


def train():
    '''
    自生成数据
    :return:
    '''
    housing = generate_california_housing_simulation()

    X = housing.drop('MedHouseVal', axis=1)
    Y = housing['MedHouseVal']

    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    ss = StandardScaler()
    x_train = ss.fit_transform(x_train)
    x_test = ss.transform(x_test)

    # 底层使用的是正规方程
    model = LinearRegression(fit_intercept=True)

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    print('权重', model.coef_)
    print('偏置', model.intercept_)
    print('predict:', y_pred)
    print('均方误差：', mean_squared_error(y_test, y_pred))
    print('平均绝对误差：', mean_absolute_error(y_test, y_pred))

def train2():
    '''
    正规方程法
    从外部数据集读取
    :return:
    '''
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep="\\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]

    x_train, x_test, y_train, y_test = train_test_split(data, target, test_size=0.2, random_state=42)

    ss = StandardScaler()
    x_train = ss.fit_transform(x_train)
    x_test = ss.transform(x_test)

    # 底层使用的是正规方程
    model = LinearRegression(fit_intercept=True)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    print('权重', model.coef_)
    print('偏置', model.intercept_)
    print('predict:', y_pred)
    print('均方误差：', mean_squared_error(y_test, y_pred))
    print('平均绝对误差：', mean_absolute_error(y_test, y_pred))
    print('均方根误差：', root_mean_squared_error(y_test, y_pred))

def train3():
    '''
    随机梯度下降法
    :return:
    '''
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep="\\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]

    x_train, x_test, y_train, y_test = train_test_split(data, target, test_size=0.2, random_state=42)

    ss = StandardScaler()
    x_train = ss.fit_transform(x_train)
    x_test = ss.transform(x_test)

    # 底层使用的是正规方程
    model = SGDRegressor(fit_intercept=True,max_iter=10000,learning_rate='constant',eta0=0.01)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    print('权重', model.coef_)
    print('偏置', model.intercept_)
    print('predict:', y_pred)
    print('均方误差：', mean_squared_error(y_test, y_pred))
    print('平均绝对误差：', mean_absolute_error(y_test, y_pred))
    print('均方根误差：', root_mean_squared_error(y_test, y_pred))

    sorted_idx = np.argsort(x_test[:,5])

    plt.plot(x_test[:,5][sorted_idx],y_pred[sorted_idx], color='red', alpha=0.6, label='真实房价')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    # generate_california_housing_simulation()
    train3()