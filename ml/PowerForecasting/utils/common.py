import pandas as pd
import numpy as np
from pathlib import Path


def data_preprocessing(path):
    """
    1.获取数据源
    2.时间格式化,专程2024-12-20 09:00:00的格式
    3.按时间升序排序
    4.去重
    """
    script_dir = Path(__file__).resolve().parent

    path = script_dir / path

    data = pd.read_csv(path)
    data["time"] = pd.to_datetime(data["time"]).dt.strftime("%Y-%m-%d %H:%m:%S")

    data.sort_values(by="time", inplace=True)

    data.drop_duplicates(inplace=True)
    return data


def mean_absolute_percentage_error(y_true, y_pred):
    n = len(y_true)
    if len(y_pred) != n:
        raise ValueError("y_true and y_pred have different number of output")
    abs_percentage_error = np.abs((y_true - y_pred) / y_true)
    return np.sum(abs_percentage_error) / n * 100


if __name__ == "__main__":
    data_preprocessing("../data/train.csv")
