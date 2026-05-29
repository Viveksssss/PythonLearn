from sklearn.preprocessing import MinMaxScaler

x_train = [[90,2,10,40],[85,1,9,35],[80,0,8,30],[75,2,7,32],[70,2,6,28]]

mms = MinMaxScaler(feature_range=(6,9))

x_train_new = mms.fit_transform(x_train)

print(x_train_new)