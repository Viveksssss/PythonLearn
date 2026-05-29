'''

一、什么是聚类
聚类是一种"无监督学习"算法，将数据分成多个组（簇），使得同一簇内的数据相似度高，不同簇间的数据相似度低。

    与分类的区别：
    分类：有标签，知道正确答案
    聚类：无标签，自动发现数据中的分组结构

二、常用聚类算法
1. K-Means聚类
最经典、最常用的聚类算法。

    原理：
        指定 K个簇中心
        迭代计算每个点到簇中心的距离
        更新簇中心位置
        重复直到收敛

    优点：简单快速，适合大数据集
    缺点：需要预先指定K值，对初始值敏感，只能发现球形簇

2. 层次聚类
构建聚类树状结构。

    原理：
        每个点初始为一个簇
        每次合并最近的两个簇
        重复直到所有点在一个簇中

    优点：不需要指定K值，可视化好
    缺点：计算复杂度高，不适合大数据

3. DBSCAN
基于密度的聚类。

    原理：
        核心点：半径内有足够多邻居
        边界点：在核心点半径内但不是心
        噪声点：不属于任何簇

    优点：能发现任意形状簇，自动处理噪声
    缺点：需要调参，对密度变化敏感
'''

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score

x , y = make_blobs(n_samples=1000,n_features=2,centers=[[-1,-1],[-1,1],[1,-1],[1,1]],cluster_std=[0.4,0.2,0.3,0.2],random_state=42)
# print(x)
print(y)
plt.figure()
plt.scatter(x[:,0],x[:,1],marker='o')
plt.show()

y_pred = KMeans(n_clusters=4).fit_predict(x)
print(y_pred)
plt.scatter(x[:,0],x[:,1],c=y_pred)
plt.show()


print(calinski_harabasz_score(x,y_pred)) # 越大越好
