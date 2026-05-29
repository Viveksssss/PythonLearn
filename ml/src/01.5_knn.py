from sklearn.datasets import load_iris
import joblib
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1.加载数据
def m_load_iris():
    iris_data = load_iris()
    return iris_data
    # print(my_data)
    # print(my_data.data) # 特征
    # print(my_data.target) # 标签
    # print(my_data.feature_names) # 特征名称
    # print(my_data.target_names) # 标签名称
    # print(my_data.DESCR) # 数据集描述
    # print(my_data.data.shape) # 数据集形状
    # print(my_data.target.shape) # 标签形状
# 2.数据可视化
def m_show_iris(show = False):
    iris_data = m_load_iris()
    iris_df = pd.DataFrame(iris_data.data,columns = iris_data.feature_names)
    iris_df['label'] = iris_data.target
    sns.lmplot(data=iris_df,x='sepal length (cm)', y='sepal width (cm)',hue='label',fit_reg=True)
    plt.title('iris_data')
    plt.tight_layout()
    if show:
        plt.show()
# 3.数据划分
def m_split_iris():
    iris_data = m_load_iris()
    x_train,x_test,y_train,y_test = train_test_split(iris_data.data,iris_data.target,test=0.2,random_state=42)

# 4.模型训练和评估
def m_train_iris():
    # 加载数据
    iris_data = load_iris()
    # 切分数据
    x_train, x_test, y_train, y_test = train_test_split(iris_data.data, iris_data.target, test_size=0.2, random_state=42)
    # 特征工程
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    # 模型训练
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(x_train, y_train)
    # 模型预测
    y_pred = knn.predict(x_test)
    y_pred_proba = knn.predict_proba(x_test)
    print(y_pred_proba)
    print(y_pred)
    print(y_test)
    # 模型评估
    score = knn.score(x_test, y_test)
    print(score*100,'%')
    print(accuracy_score(y_test, y_pred))

    plt.scatter(x_test[:,2], y_test,c='b',  label='实际值', s=8)
    plt.scatter(x_test[:,2], y_pred, c='r', label='预测值', s=8)

    plt.show()

if __name__ == '__main__':
    m_train_iris()