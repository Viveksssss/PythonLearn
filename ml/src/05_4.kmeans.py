import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,calinski_harabasz_score

def main():
    data = pd.read_csv("./data/customers.csv")
    # print(data.info())
    x = data.iloc[:,3:5]
    sse = []
    sc = []

    for i in range(2,11):
        kmeans = KMeans(n_clusters=i)
        kmeans.fit(x)
        sse.append(kmeans.inertia_)
        ret = kmeans.predict(x)
        sc.append(silhouette_score(x,ret))

    print(sse)
    print(sc)
    plt.plot(range(2,11),sse)
    plt.title('the elbow method')
    plt.xlabel('number of clusters')
    plt.ylabel('sse')
    plt.grid()
    plt.show()


    plt.title('sc')
    plt.plot(range(2,11),sc)
    plt.grid()
    plt.show()

def main2():
    data = pd.read_csv('./data/customers.csv')
    x = data.iloc[:,[3,4]]
    kmeans = KMeans(n_clusters=5)
    kmeans.fit(x)
    y_kmeans = kmeans.predict(x)

    # 第0组
    plt.scatter(x.values[y_kmeans == 0,0],x.values[y_kmeans==0,1],s=100,c='red',label='Standard')
    # 第1组
    plt.scatter(x.values[y_kmeans == 1,0],x.values[y_kmeans==1,1],s=100,c='blue',label='Traditional')
    # 第2组
    plt.scatter(x.values[y_kmeans == 2,0],x.values[y_kmeans==2,1],s=100,c='green',label='Normal')
    # 第3组
    plt.scatter(x.values[y_kmeans == 3,0],x.values[y_kmeans==3,1],s=100,c='cyan',label='TA')
    # 第4组
    plt.scatter(x.values[y_kmeans == 4,0],x.values[y_kmeans==4,1],s=100,c='black',label='Centroids')
    

    plt.title('Clusters of customers')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main2()

