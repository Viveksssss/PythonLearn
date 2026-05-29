'''
    x' = (x - mean) / σ
'''

from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib

x_train = np.array([[90,2,10,40],[85,1,9,35],[80,0,8,30],[75,2,7,32],[70,2,6,28]])

mms = StandardScaler()

x_train_new = mms.fit_transform(x_train)
joblib.dump(mms, 'models/scaler.joblib')

# print(np.mean(x_train, axis=0))
# print(np.var(x_train, axis=0))
# print(np.std(x_train, axis=0))

print(x_train_new)
print(mms.mean_) # 均值
print(mms.var_) # 方差
print(mms.scale_) # 标准差