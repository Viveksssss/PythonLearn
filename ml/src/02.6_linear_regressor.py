

'''
    大部分初学者会认为模型的能力体现在“在某个特定阈值下准不准”。
    但实际上，一个优秀的模型，其本质能力是：
        无论你把标准定得严（高阈值）还是松（低阈值），
        它总能比一个胡乱猜的模型，更倾向于把正样本（小偷）排在负样本（好人）前面。
    ROC曲线遍历所有阈值，就是为了验证这个“倾向性”。


    1. 阈值极高（非常严格）：我只抓分数 > 95 的人
    这测试的是：模型的“精准打击”能力。
    优秀的模型：会把仅有的3个小偷里的2个排在95分以上，而3个好人都排在95分以下。
    糟糕的模型：可能1个小偷在95分以上，但有2个好人也混进来了。
    此时ROC的点在左上方（FPR低，TPR中等）。如果你的模型在这里就表现不佳，说明它连最确定的样本都分不清。

    2. 阈值中等（标准正常）：我抓分数 > 60 的人
    这测试的是：模型的“一般区分”能力。
    优秀的模型：3个小偷全部抓住（TPR=1），同时只误抓了0.5个好人（FPR=0.17）。
    糟糕的模型：可能只抓住2个小偷，却误抓了2个好人。
    这是模型最常用的工作点。

    3. 阈值极低（非常宽松）：我抓分数 > 10 的人
    这测试的是：模型的“宁可错杀一千，不放过一个”的潜力。
    优秀的模型：虽然放进来很多好人（FPR高），但它确保所有小偷早在分数较高时就已经被抓住了（TPR早就达到1了）。
    糟糕的模型：可能到现在还有1个小偷没抓住，因为它把小偷排到了最后。
    此时ROC的点在右上角（FPR高，TPR接近1）。

    ROC曲线遍历所有阈值，不是为了看模型在“某一个点”表现多好，而是为了画出模型的“能力边界”。
    这条边界越接近左上角，就说明模型的内在本领——将正负样本彻底分开的排序能力——越强。
    这让你可以公平地比较不同模型，而不必争论“到底该用哪个阈值比较好”。

    这就像你有一个金属探测器（模型）。
        左上角：只要有金子（正样本）它就响，而碰到铁钉（负样本）它绝对不响。完美！
        接近左上角：碰到金子90%会响，碰到铁钉只有10%会误响。非常好用的探测器。
        对角线：碰到金子和铁钉，响的概率都是50%。这跟抛硬币没区别，废物一个。

    如果ROC曲线整体越靠近左上角，就意味着模型能力很强，并且“阈值”这个超参数对最终性能的影响相对很小。
'''


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.metrics import confusion_matrix,roc_auc_score,classification_report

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
res = classification_report(y_train, y_pred_A)
print(res)

print(cm2)
print(pd.DataFrame(cm2, index = ['恶性','良性'], columns = ['恶性','良性']))
print(f'精确率:{precision_score(y_train, y_pred_B,pos_label='恶性')}')
print(f'召回率:{recall_score(y_train, y_pred_B,pos_label='恶性')}')
print(f'F1分数:{f1_score(y_train, y_pred_B,pos_label='恶性')}')
print(f'准确率:{accuracy_score(y_train, y_pred_B)}')
res = classification_report(y_train, y_pred_B)
print(res)