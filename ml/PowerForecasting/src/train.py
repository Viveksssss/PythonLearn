# -*- coding: utf-8 -*-
import os
import pandas as pd
import matplotlib.pyplot as plt
import datetime
from utils.log import Logger
from utils.common import data_preprocessing
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, r2_score
import joblib
from pathlib import Path

plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
plt.rcParams["font.size"] = 15


class PowerLoadModel(object):
    def __init__(self, filename):
        # 配置日志记录
        logfile_name = "train_" + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        script_dir = Path(__file__).resolve().parent
        self.logfile = Logger("../", logfile_name)
        # 获取数据源
        self.data_source = data_preprocessing(filename)


# def ana_data(data):
#     '''
#     1.查看数据整体情况
#     2.负荷整体的分布情况
#     3.各个小时的平均负荷趋势，看一下负荷在一天中的变化情况
#     4.各个月份的平均负荷趋势，看一下负荷在一年中的变化情况
#     5.工作日与周末的平均负荷情况，看一下工作日的负荷与周末的负荷是否有区别
#     :param data:
#     :return:
#     '''
#
#     data = data.copy(deep=True)
#     fig = plt.figure(figsize=(20,32))
#
#     # 直方图
#     ax1 = fig.add_subplot(411)
#     ax1.hist(data['power_load'],bins=100)
#     ax1.set_title('负荷分布直方图')
#
#     # 哥哥小时的平均负荷趋势
#     ax2 = fig.add_subplot(412)
#     data['hour'] = data['time'].str[11:13]
#     data_hour_avg = data.groupby(by='hour',as_index=False)['power_load'].mean()
#     ax2.plot(data_hour_avg['hour'],data_hour_avg['power_load'])
#     ax2.set_title('各小时的平均负荷趋势图')
#     ax2.set_xlabel('小时')
#     ax2.set_ylabel('平均负荷')
#
#     ax3 = fig.add_subplot(413)
#     data['month'] = data['time'].str[5:7]
#     data_month_avg = data.groupby(by='month', as_index=False)['power_load'].mean()
#     ax3.plot(data_month_avg['month'], data_month_avg['power_load'])
#     ax3.set_title('各月的平均负荷趋势图')
#     ax3.set_xlabel('月份')
#     ax3.set_ylabel('平均负荷')
#
#     ax4 = fig.add_subplot(414)
#     data['week_day'] = data['time'].apply(lambda x: pd.to_datetime(x).weekday())
#     data['is_workday'] = data['week_day'].apply(lambda x:1 if x<=4 else 0)
#     # power_load_workday_avg = data[data['is_workday'] == 1]['power_load'].mean()
#     # power_load_holiday_avg = data[data['is_workday'] == 0]['power_load'].mean()
#     # ax4.bar(x=['工作日平均负荷','周末平均负荷'],height=[power_load_workday_avg,power_load_holiday_avg])
#     power_load_avg = data.groupby(by='is_workday',as_index=False)['power_load'].mean()
#     ax4.bar(x=['工作日平均负荷','周末平均负荷'],height=power_load_avg.iloc[:,1])
#     ax4.set_ylabel('平均负荷')
#     ax4.set_xlabel('工作日与周末的平均负荷对比')
#
#     plt.tight_layout()
#     plt.savefig('../data/fig/change.png')
#     plt.show()


def plot_daily_load_profile(data, save_path='../data/fig/fig2_daily_load_profile.png'):
    """
    绘制论文用日负荷曲线图（各小时平均负荷）
    """
    # 复制数据避免污染原DataFrame
    df = data.copy()

    # 提取小时 (0-23)
    df['hour'] = pd.to_datetime(df['time']).dt.hour

    # 按小时分组计算平均负荷
    hourly_avg = df.groupby('hour')['power_load'].mean().reset_index()

    # 设置论文绘图风格
    plt.rcParams['font.family'] = 'WenQuanYi Zen Hei'  # 或者其他中文字体如 'SimHei'
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(12, 6))

    # 绘制折线图
    ax.plot(hourly_avg['hour'], hourly_avg['power_load'],
            marker='o',  # 添加圆形标记点
            linestyle='-',  # 实线
            linewidth=2,
            color='#2E86AB',  # 专业蓝色
            markersize=6,
            markerfacecolor='#A23B72',  # 标记点颜色
            markeredgewidth=1.5,
            markeredgecolor='black')

    # 标注早晚高峰
    morning_peak = hourly_avg.loc[hourly_avg['power_load'].idxmax()]  # 简单找最大值示例，实际可能是多峰
    # 这里可以根据实际数据手动标注大致位置，示例标注11点和20点
    ax.annotate('早高峰', xy=(11, hourly_avg[hourly_avg['hour'] == 11]['power_load'].values[0]),
                xytext=(9, 900), arrowprops=dict(arrowstyle='->', color='#D62828'))
    ax.annotate('晚高峰', xy=(20, hourly_avg[hourly_avg['hour'] == 20]['power_load'].values[0]),
                xytext=(17, 950), arrowprops=dict(arrowstyle='->', color='#D62828'))
    ax.annotate('凌晨低谷', xy=(4, hourly_avg[hourly_avg['hour'] == 4]['power_load'].values[0]),
                xytext=(1, 600), arrowprops=dict(arrowstyle='->', color='#2A9D8F'))

    # 设置坐标轴
    ax.set_xlabel('小时 (h)', fontsize=16)
    ax.set_ylabel('平均电力负荷 (MW)', fontsize=16)
    ax.set_title('图2 单日各小时平均电力负荷曲线', fontsize=18, pad=20)

    # 设置x轴刻度为0-23
    ax.set_xticks(range(0, 24))
    ax.set_xlim(-0.5, 23.5)

    # 添加网格，增加可读性
    ax.grid(True, linestyle='--', alpha=0.6)

    # 紧凑布局并保存
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"图片已保存至: {save_path}")


def ana_data(data):
    '''
    1.查看数据整体情况
    2.负荷整体的分布情况
    3.各个小时的平均负荷趋势，看一下负荷在一天中的变化情况
    4.各个月份的平均负荷趋势，看一下负荷在一年中的变化情况
    5.工作日与周末的平均负荷情况，看一下工作日的负荷与周末的负荷是否有区别
    :param data:
    :return:
    '''

    data = data.copy(deep=True)
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))  # 2行2列，调整高度为12

    # 直方图 - 第1行第1列
    axes[0, 0].hist(data['power_load'], bins=100)
    axes[0, 0].set_title('负荷分布直方图')
    axes[0, 0].set_xlabel('负荷')
    axes[0, 0].set_ylabel('频数')

    # 各个小时的平均负荷趋势 - 第1行第2列
    data['hour'] = data['time'].str[11:13]
    data_hour_avg = data.groupby(by='hour', as_index=False)['power_load'].mean()
    axes[0, 1].plot(data_hour_avg['hour'], data_hour_avg['power_load'])
    axes[0, 1].set_title('各小时的平均负荷趋势图')
    axes[0, 1].set_xlabel('小时')
    axes[0, 1].set_ylabel('平均负荷')

    # 各个月份的平均负荷趋势 - 第2行第1列
    data['month'] = data['time'].str[5:7]
    data_month_avg = data.groupby(by='month', as_index=False)['power_load'].mean()
    axes[1, 0].plot(data_month_avg['month'], data_month_avg['power_load'])
    axes[1, 0].set_title('各月的平均负荷趋势图')
    axes[1, 0].set_xlabel('月份')
    axes[1, 0].set_ylabel('平均负荷')

    # 工作日与周末的平均负荷情况 - 第2行第2列
    data['week_day'] = data['time'].apply(lambda x: pd.to_datetime(x).weekday())
    data['is_workday'] = data['week_day'].apply(lambda x: 1 if x <= 4 else 0)
    power_load_avg = data.groupby(by='is_workday', as_index=False)['power_load'].mean()
    axes[1, 1].bar(x=['工作日平均负荷', '周末平均负荷'], height=power_load_avg.iloc[:, 1])
    axes[1, 1].set_ylabel('平均负荷')
    axes[1, 1].set_xlabel('工作日与周末的平均负荷对比')
    axes[1, 1].set_title('工作日与周末平均负荷对比')

    plt.tight_layout()
    plt.savefig('../data/fig/change.png')
    plt.show()

def feature_engineering(data,logger):
    """
    对给定的数据源，进行特征工程处理，提取出关键的特征
    1.提取出时间特征：月份、小时
    2.提取出相近时间窗口中的负荷特征：step大小窗口的负荷
    3.提取昨日同时刻负荷特征
    4.剔除出现空值的样本
    5.整理时间特征，并返回
    :param data: 数据源
    :param logger: 日志
    :return:
    """
    # 分离小时/天
    feature_data = data.copy()
    feature_data['hour'] = feature_data['time'].str[11:13]
    feature_data['month'] = feature_data['time'].str[5:7]
    # 热编码
    hour_and_month_data = pd.get_dummies(feature_data[['hour','month']]).astype(int)
    print(hour_and_month_data.head(10))
    feature_data = pd.concat([feature_data,hour_and_month_data],axis=1)
    # print(feature_data.head(10))
    # 提取出近3个小时的power
    window_size = 3
    shift_list = [feature_data['power_load'].shift(i) for i in range(1,window_size+1)]
    shift_data = pd.concat(shift_list,axis=1)
    shift_data.columns=['前' + str(i) + '小时' for i in range(1,window_size+1)]
    feature_data = pd.concat([feature_data,shift_data],axis=1)
    # 昨天的时间
    time_load_dict = feature_data.set_index('time')['power_load'].to_dict()
    feature_data['yesterday_time'] = feature_data['time'].apply(lambda x:(pd.to_datetime(x) - pd.to_timedelta('1d')).strftime('%Y-%m-%d %H:%M:%S'))
    feature_data['yesterday_load'] = feature_data['yesterday_time'].apply(lambda x:time_load_dict.get(x))
    feature_data.dropna(inplace=True)

    feature_columns = list(hour_and_month_data.columns) + list(shift_data.columns) + ['yesterday_load']

    return feature_data,feature_columns

def model_train(data,features,logger):
    """
    1.数据集切分
    2.网格化搜索与交叉验证
    3.模型实例化
    4.模型训练
    5.模型评价
    6.模型保存
    :param data: 特征工程处理后的输入数据
    :param features: 特征名称
    :param logger: 日志对象
    :return:
    """
    # x/y
    x_data = data[features]
    y_data = data['power_load']
    # 数据分割
    x_train,x_test,y_train,y_test = train_test_split(x_data,y_data,test_size=0.3,random_state=23)
    # # 网格化搜索
    # param_dict = {
    #     'n_estimators' : [50,100,150,200],
    #     'max_depth': [3,6,9],
    #     'learning_rate':[0.2,0.1,0.01]
    # }
    #
    # logger.info('开始进行网格化搜索')
    # grid_cv = GridSearchCV(estimator=XGBRegressor(),param_grid=param_dict,cv=3)
    # grid_cv.fit(x_train,y_train)
    #
    # logger.info('网格化搜索结束')
    # logger.info(f'最优参数:{grid_cv.best_params_}')
    # joblib.dump(grid_cv,'../model/xgb.pkl')
    # logger.info(f'保存模型 : model/xgb.pkl')

    xgb = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.1)
    xgb.fit(x_train, y_train)
    # 4.模型评价
    # 4.1模型在训练集上的预测结果
    y_pred_train = xgb.predict(x_train)
    # 4.2模型在测试集上的预测结果
    y_pred_test = xgb.predict(x_test)
    # 4.3模型在训练集上的MSE、MAPE
    mse_train = mean_squared_error(y_true=y_train, y_pred=y_pred_train)
    mae_train = mean_absolute_error(y_true=y_train, y_pred=y_pred_train)
    r_train   = r2_score(y_train,y_pred_train)
    print(f"模型在训练集上的均方误差：{mse_train}")
    print(f"模型在训练集上的平均绝对误差：{mae_train}")
    print(f"模型在训练集上的r2误差：{r_train}")
    # 4.4模型在测试集上的MSE、MAPE
    mse_test = mean_squared_error(y_true=y_test, y_pred=y_pred_test)
    mae_test = mean_absolute_error(y_true=y_test, y_pred=y_pred_test)
    r_test = r2_score(y_true=y_test, y_pred=y_pred_test)
    print(f"模型在测试集上的均方误差：{mse_test}")
    print(f"模型在测试集上的平均绝对误差：{mae_test}")
    print(f"模型在测试集上的r2误差：{r_test}")
    logger.info("=========================模型训练完成=============================")
    logger.info(f"模型在训练集上的均方误差：{mse_train}")
    logger.info(f"模型在训练集上的平均绝对误差：{mae_train}")
    logger.info(f"模型在测试集上的均方误差：{mse_test}")
    logger.info(f"模型在测试集上的平均绝对误差：{mae_test}")
    # 5.模型保存
    joblib.dump(xgb, '../model/xgb.pkl')

if __name__ == "__main__":
    model = PowerLoadModel("../data/test.csv")
    ana_data(model.data_source)
    feature_data,feature_columns = feature_engineering(model.data_source,model.logfile)
    # 模型训练
    model_train(feature_data,feature_columns,model.logfile)
