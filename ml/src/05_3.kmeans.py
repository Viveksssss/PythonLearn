'''

    聚类算法，SSE+肘部法，SC轮廓系数，CH轮廓系数
        1.SSE+肘部法
            - 所有簇的样本到质心的误差平方和
            - 随着K的增大，SSE会逐渐降低
            - SSE越小代表簇内样本越集中
        2.SC轮廓系数法
            - 轮廓系数的核心思想是：好的聚类应当是“簇内尽可能紧凑，簇间尽可能远离”。
            - s(i) = ( b - a )/ max(a,b)
                - a(i)(凝聚度):样本i到同簇内其他所有样本的平均距离
                - b(i)(分离度):样本i到最近的一个簇内的所有样本的平均距离  
                - s(i) ∈ [-1,1]
                  - 越接近1,越合理
                  - 越接近0,说明样本处于两个簇的决策边界上，两个簇有重叠
                  - 越接近-1,样本可能被错误的分配到了当前簇中
            - 优点:
                - 直观：数值范围有明确的物理意义，易于解释
                - 无监督：不需要数据的真实标签，非常适合真实场景下的聚类评估 
            - 缺点:
                - 计算复杂度高：需要计算所有样本点之间的距离，在大规模数据集上会比较慢 
                - 不适合非凸簇：对基于密度的聚类（如 DBSCAN）或非球形簇的评估效果欠佳 
        3.CH轮廓系数法
             - CH = SSB(k-1) / SSW(N-k)
                - k聚类数,N样本总数
                - CH 越大 → 聚类效果越好（SSB 相对大，SSW 相对小）
             - SSW: Σ(i from 1 to K) Σ (x∈Ci)||x - μi||²
                - 表示所有簇内样本到各自簇中心的距离平方和
             - SSB: Σ(i from 1 to K)ni||μi - μ||²
                - 表示个簇中心到全局中心的加权距离平方和
                - n1为第i簇的样本树,μ为全局均值
        总结:SSE越小越好,SC/CH越大越好

''' 
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score,calinski_harabasz_score

def main1():

    see = list()

    x , y = make_blobs(n_samples=1000,
                       n_features=2,
                       centers=[[-1,1],[0,0],[1,1],[2,2]],
                       cluster_std=[0.4,0.2,0.2,0.2],
                       random_state=23
    )

    for k in range(1,100):
        estimater = KMeans(n_clusters=k,random_state=23,max_iter=1000)
        estimater.fit(x)
        see.append(estimater.inertia_)

    print(see)
    max_value = max(see)
    print(f'{see.index(max_value)}-max_value:{max_value}')

    plt.figure(figsize=(20,10))
    plt.title('SEE curves')
    plt.xticks(range(0,100,1))
    plt.xlabel('K')
    plt.ylabel('SEE')
    plt.grid()
    plt.plot(range(1,100),see,marker='o')
    plt.show()



def main2():
    
    sc = list()

    x , y = make_blobs(n_samples=1000,
                       n_features=2,
                       centers=[[-1,1],[0,0],[1,1],[2,2]],
                       cluster_std=[0.4,0.2,0.2,0.2],
                       random_state=23
    )
    
    # 从2 开始,考虑簇外
    for k in range(2,100):
        estimater = KMeans(n_clusters=k,random_state=23,max_iter=1000)
        y_pred = estimater.fit_predict(x)
        sc.append(silhouette_score(x,y_pred))

    print(sc)
    max_value = max(sc)
    print(f'{sc.index(max_value)}-max_value:{max_value}')

    plt.figure(figsize=(20,10))
    plt.title('SC curves')
    plt.xticks(range(0,100,1))
    plt.xlabel('K')
    plt.ylabel('SC')
    plt.grid()
    plt.plot(range(2,100),sc,marker='o')
    plt.show()

def main3():
    sc = list()

    x , y = make_blobs(n_samples=1000,
                       n_features=2,
                       centers=[[-1,1],[0,0],[1,1],[2,2]],
                       cluster_std=[0.4,0.2,0.2,0.2],
                       random_state=23
                       )

    # 从2 开始,考虑簇外
    for k in range(2,100):
        estimater = KMeans(n_clusters=k,random_state=23,max_iter=1000)
        y_pred = estimater.fit_predict(x)
        sc.append(calinski_harabasz_score(x,y_pred))

    print(sc)
    max_value = max(sc)
    print(f'{sc.index(max_value)}-max_value:{max_value}')

    plt.figure(figsize=(20,10))
    plt.title('CH curves')
    plt.xticks(range(0,100,1))
    plt.xlabel('K')
    plt.ylabel('CH')
    plt.grid()
    plt.plot(range(2,100),sc,marker='o')
    plt.show()

if __name__ == '__main__':
    main3()
