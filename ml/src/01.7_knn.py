from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
import joblib
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

def show_digit(idx):
    data = pd.read_csv('../data/digits.csv')
    if idx < 0 or idx >= len(data) - 1:
        return

    x = data.iloc[:,1:] # 特征
    # x.iloc[idx] = x.iloc[idx].map(lambda x: 0 if x == 0 else 255)

    # print(x.iloc[idx].shape)
    # print(x.iloc[idx].values)

    y = data.iloc[:,0] # 标签

    data_ = x.iloc[idx].values.reshape(28,-1)
    print(data_)
    plt.rcParams['toolbar'] = 'None'
    plt.axis('off')
    plt.tight_layout()
    plt.imshow(data_,cmap='gray')
    plt.show()
def train_model():
    data = pd.read_csv('../data/digits.csv')
    x = data.iloc[:,1:] # 特征
    y = data.iloc[:,0] # 标签

    # 数据标准化
    x = x / 255

    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,stratify=y,random_state=42)

    estimator = KNeighborsClassifier()
    param_dict = {'n_neighbors': [i for i in range(1, 11, 2)]}

    estimator = GridSearchCV(estimator, param_dict, cv=4)
    estimator.fit(x_train, y_train)

    print(f'训练集得分：{estimator.score(x_train,y_train)}')

    joblib.dump(estimator, 'models/model1.pkl')

def use_model():
    img = plt.imread('../data/demo.png')
    estimator = joblib.load('models/model1.pkl')
    img = img.reshape(1,-1)
    y_pred = estimator.predict(img)
    print(y_pred)


if __name__ == '__main__':
    # train_model()
    use_model()

