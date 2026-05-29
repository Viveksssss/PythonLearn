import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.metrics import confusion_matrix

import pandas

y_train = ['恶性','恶性','恶性','恶性','恶性','恶性','良性','良性','良性','良性']
y_pred_A =  ['恶性','恶性','恶性','良性','良性','良性','良性','良性','良性','良性']
y_pred_B = ['恶性','恶性','恶性','恶性','恶性','恶性','良性','恶性','恶性','恶性']

cm = confusion_matrix(y_train, y_pred_A)
cm2 = confusion_matrix(y_train, y_pred_B)
print(cm)
print(pd.DataFrame(cm, index = ['恶性','良性'], columns = ['恶性','良性']))
print(f'精确率:{precision_score(y_train, y_pred_A,pos_label='恶性')}')
print(f'召回率:{recall_score(y_train, y_pred_A,pos_label='恶性')}')
print(f'F1分数:{f1_score(y_train, y_pred_A,pos_label='恶性')}')
print(f'准确率:{accuracy_score(y_train, y_pred_A)}')

print(cm2)
print(pd.DataFrame(cm2, index = ['恶性','良性'], columns = ['恶性','良性']))
print(f'精确率:{precision_score(y_train, y_pred_B,pos_label='恶性')}')
print(f'召回率:{recall_score(y_train, y_pred_B,pos_label='恶性')}')
print(f'F1分数:{f1_score(y_train, y_pred_B,pos_label='恶性')}')
print(f'准确率:{accuracy_score(y_train, y_pred_B)}')