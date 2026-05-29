# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
import datetime
from pandas.core.computation.expressions import evaluate
from utils.log import Logger
from utils.common import data_preprocessing
from sklearn.metrics import mean_absolute_error
import matplotlib.ticker as mick
import joblib
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
plt.rcParams["font.size"] = 15


class PowerLoadPredict(object):
    def __init__(self, filename):
        # 配置日志记录
        logfile_name = "predict_" + datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        self.logfile = Logger('../', logfile_name)
        # 获取数据源
        data_full = data_preprocessing(filename)
        self.data_source = data_full
        # 历史数据转为字典，key:时间，value:负荷，目的是为了避免频繁操作dataframe，提高效率。实际开发场景中可以使用redis进行缓存
        self.data_dict = self.data_source.set_index('time')['power_load'].to_dict()


def pred_deature_extract(data_dict,time,logger):
    """
    预测数据解析特征，保持与模型训练时的特征列名一致
    1.解析时间特征
    2.解析时间窗口特征
    3.解析昨日同时刻特征
    :param data_dict:历史数据，字典格式，key：时间，value:负荷
    :param time:预测时间，字符串类型，格式为2024-12-20 09:00:00
    :param logger:日志对象
    :return:
    """
    # 特征列清单
    feature_names = ['hour_00', 'hour_01', 'hour_02', 'hour_03', 'hour_04', 'hour_05',
                     'hour_06', 'hour_07', 'hour_08', 'hour_09', 'hour_10', 'hour_11',
                     'hour_12', 'hour_13', 'hour_14', 'hour_15', 'hour_16', 'hour_17',
                     'hour_18', 'hour_19', 'hour_20', 'hour_21', 'hour_22', 'hour_23',
                     'month_01', 'month_02', 'month_03', 'month_04', 'month_05', 'month_06',
                     'month_07', 'month_08', 'month_09', 'month_10', 'month_11', 'month_12',
                     '前1小时', '前2小时', '前3小时', 'yesterday_load']

    hour_part = []
    pred_hour = time[11:13]
    for i in range(24):
        if pred_hour == feature_names[i][5:7]:
            hour_part.append(1)
        else :
            hour_part.append(0)

    month_part = []
    pred_month = time[5:7]
    for i in range(24,36):
        if pred_month == feature_names[i][6:8]:
            month_part.append(1)
        else:
            month_part.append(0)

    # last_1h_time = (pd.to_datetime('time') - pd.to_timedelta('1d')).strftime('%Y-%m-%d %H:%M:%S')
    # last_1h_load = data_dict.get(last_1h_time,600)

    window = 3
    last_time = [(pd.to_datetime(time) - pd.to_timedelta(f'{i}h')).strftime('%Y-%m-%d %H:%M:%S') for i in range(1,window+1)]
    last_load = [data_dict.get(ltime,600) for ltime in last_time]

    # 昨日同时刻负荷
    last_day_time = (pd.to_datetime(time) - pd.to_timedelta('1D')).strftime('%Y-%m-%d %H:%M:%S')
    last_day_load = data_dict.get(last_day_time, 600)

    his_part = last_load + [ last_day_load ]
    # 特征数据，包含小时特征数据，月份特征数据，历史负荷数据
    feature_list = [ hour_part + month_part + his_part]
    # feature_list需要转成dataframe并返回，所以这里用append变成一个二维列表
    # print(feature_list)
    feature_df = pd.DataFrame(feature_list,columns=feature_names)
    # print(feature_df)
    return feature_df,feature_names

def prediction_plot(data):
    fig = plt.figure(figsize=(40,20))
    ax = fig.add_subplot()
    ax.plot(data['时间'],data['真实值'],label='真实值')
    ax.plot(data['时间'],data['预测值'],label='预测值')
    ax.set_ylabel('负荷')
    ax.set_title('预测负荷以及真实负荷的折线图')
    ax.xaxis.set_major_locator(mick.MultipleLocator(50))

    plt.xticks(rotation=45)
    plt.legend()
    plt.savefig('../data/fig/预测效果.png')
    plt.show()

if __name__ == '__main__':
    model = PowerLoadPredict('../data/test.csv')
    # print(model.data_source)
    estimator = joblib.load('../model/xgb.pkl')
    # model.data_source
    pre_time =  model.data_source[model.data_source['time'] >= '2015-08-01 00:00:00']['time']
    evaluate_list = []
    for pred_time in pre_time:
        time_dict = {k: v for k, v in model.data_dict.items() if k < pred_time}
        feature_df, _ = pred_deature_extract(time_dict, pred_time, model.logfile)

        y_pred = estimator.predict(feature_df)
        # 获取真实值（从字典中获取）
        true_value = model.data_dict.get(pred_time, 500)
        evaluate_list.append([pred_time, true_value, y_pred[0]])
    evaluate_df = pd.DataFrame(evaluate_list,columns=['时间','真实值','预测值'])
    mae_score = mean_absolute_error(evaluate_df['真实值'], evaluate_df['预测值'])
    print(f'模型对新数据进行预测的平均绝对误差:{mae_score}')
    # model.logfile.info(f'模型对于新数据的平均误差:{mae_score}')
    prediction_plot(evaluate_df)
