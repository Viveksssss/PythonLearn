'''
    交叉验证：
        数据分为n份，每次取其中一份作为测试集，其余n-1份作为训练集，进行n次训练和测试，最终取平均值作为结果
        第1次： [1,2,3] 4
        第2次： [2,3,4] 1
        第3次： [3,4,1] 2
        第4次： [4,1,2] 3
        平均值： 2.5
    网格搜索：
        寻找最优超参，接受可能的参数进行交叉验证

'''

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV

datas = load_iris()

x_train,x_test, y_train, y_test = train_test_split(datas.data, datas.target, test_size=0.2, random_state=22)

sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

estimator = KNeighborsClassifier()
param_dict = {'n_neighbors':[i for i in range(1,11,2)]}

estimator = GridSearchCV(estimator, param_dict, cv=4)
estimator.fit(x_train, y_train)

# 最好的超参
print(estimator.best_params_)
# 最优评分
print(estimator.best_score_)
# 最好的模型
print(estimator.best_estimator_)
# 具体交叉验证结果
print(estimator.cv_results_)

# 模型评估
y_pret = estimator.predict(x_test)
print(accuracy_score(y_test, y_pret))