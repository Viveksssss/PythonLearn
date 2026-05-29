'''

1.当前函数用来求每一个位置处的最快梯度下降方向📉,也就是梯度计算的核心函数
    def compute_cost(x,y,w,b):
        m = x.shape[0]
        cost = 0
        for i in range(m):
            f_wb = w*x[i]+b
            cost = cost + (f_wb -y[i])**2
        total_cost = 1/(2*m)*cost
        return float(total_cost)

2.这个函数用于多次迭代调用，相当于一个位置计算一次，每次寻找当前最优方向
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

'''
