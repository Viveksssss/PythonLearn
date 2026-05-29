import matplotlib.pyplot as plt
import math,copy
import numpy as np


def compute_cost(x,y,w,b):
    m = x.shape[0]
    cost = 0
    for i in range(m):
        f_wb = w*x[i]+b
        cost = cost + (f_wb -y[i])**2
    total_cost = 1/(2*m)*cost
    return float(total_cost)

def compute_gradient(x,y,w,b):
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0
    for i in range(m):
        f_wb = w*x[i]+b
        dj_dw_i = (f_wb - y[i])*x[i]
        dj_db_i = f_wb - y[i]
        dj_dw += dj_dw_i
        dj_db += dj_db_i
    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_dw,dj_db


def gradient_descent(x,y,w_in,b_in,alpha,num_iters,cost_func,gradient_func):
    W = copy.deepcopy(w_in)
    J_His = []
    P_His = []
    b = b_in
    w = w_in

    for i in range(num_iters):
        dj_dw,dj_db = gradient_func(x,y,w,b)
        b = b - alpha*dj_db
        w = w - alpha*dj_dw

        if (i < 100000):
            J_His.append(cost_func(x,y,w,b))
            P_His.append([w,b])
        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:4}: Cost {J_His[-1]:0.2e} ",
                  f"dj_dw: {dj_dw: 0.3e}, dj_db: {dj_db: 0.3e}  ",
                  f"w: {w: 0.3e}, b:{b: 0.5e}")
    return w, b, J_His, P_His




tmp = [
    [2104,3,399900],
    [1600,3,329900],
    [2400,3,369000],
    [1416,2,232000],
    [3000,4,539900],
    [1985,4,299900],
    [1534,3,314900],
    [1427,3,198999],
    [1380,3,212000],
    [1494,3,242500],
    [1940,4,239999],
    [2000,3,347000],
    [1890,3,329999],
    [4478,5,699900],
    [1268,3,259900],
    [2300,4,449900],
    [1320,2,299900],
    [1236,3,199900],
    [2609,4,499998],
    [3031,4,599000],
    [1767,3,252900],
    [1888,2,255000],
    [1604,3,242900],
    [1962,4,259900],
    [3890,3,573900],
    [1100,3,249900],
    [1458,3,464500],
    [2526,3,469000],
    [2200,3,475000],
    [2637,3,299900],
    [1839,2,349900],
    [1000,1,169900],
    [2040,4,314900],
    [3137,3,579900],
    [1811,4,285900],
    [1437,3,249900],
    [1239,3,229900],
    [2132,4,345000],
    [4215,4,549000],
    [2162,4,287000],
    [1664,2,368500],
    [2238,3,329900],
    [2567,4,314000],
    [1200,3,299000],
    [852,2,179900],
    [1852,4,299900],
    [1203,3,239500],
]

data = np.array(tmp)
x_train = data[:,0]
y_train = data[:,2]

w_init = 0
b_init = 0
# some gradient descent settings
iterations = 100000
tmp_alpha = 1.0e-10
# run gradient descent
w_final, b_final, J_hist, p_hist = gradient_descent(x_train ,y_train, w_init, b_init, tmp_alpha,
                                                    iterations, compute_cost, compute_gradient)
print(f"(w,b) found by gradient descent: ({w_final:8.4f},{b_final:8.4f})")
import matplotlib.pyplot as plt
import numpy as np

# ... 你的梯度下降代码 ...

# 创建更美观的图表
plt.figure(figsize=(12, 5))

# 子图1：成本下降曲线
plt.subplot(1, 2, 1)
plt.plot(J_hist, 'b-', linewidth=2)
plt.title('Cost vs. Iterations', fontsize=14)
plt.xlabel('Iterations', fontsize=12)
plt.ylabel('Cost', fontsize=12)
plt.grid(True, alpha=0.3)
# 可选：使用对数坐标看收敛过程
# plt.yscale('log')

plt.subplot(1, 2, 2)

plt.scatter(x_train, y_train, c='blue', alpha=0.6, s=50)

# 拟合线
x_line = np.linspace(x_train.min(), x_train.max(), 100)
y_line = w_final * x_line + b_final
plt.plot(x_line, y_line, 'r-', linewidth=2)

# 设置坐标轴范围正好贴合数据
plt.xlim(x_train.min(), x_train.max())
plt.ylim(y_train.min(), y_train.max())

plt.xlabel('Area (sq ft)')
plt.ylabel('Price ($)')
plt.title('Housing Price Prediction')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()