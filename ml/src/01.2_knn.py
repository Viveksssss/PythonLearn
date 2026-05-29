'''
    思路：
        1.分类问题->投票
        2.回归问题->平均
    实现：
        1.导包
        2.准备训练集
        3.创建模型对象
        4.模型训练
        5.模型预测
'''
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor

x_train,y_train = [[0,0,1],[1,1,0],[3,10,10],[4,11,12]],[0.1,0.2,0.3,0.4]
x_test = [[3,11,10]]

knn = KNeighborsRegressor(n_neighbors=2)

knn.fit(x_train,y_train)

res = knn.predict(x_test)
print(f"final result:{res}")
