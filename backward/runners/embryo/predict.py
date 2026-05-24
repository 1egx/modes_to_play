import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

import mindspore as ms
from mindspore import Tensor, ops
from mindspore.train.serialization import load_checkpoint, load_param_into_net

from .model import Net
from .config import FEATURE_COLS, SKIP_COLS, MODEL_PATH

# 全局scaler（在runner.py初始化时设置）
_global_scaler = None

def set_scaler(scaler):
    """设置训练时拟合的scaler"""
    global _global_scaler
    _global_scaler = scaler

def get_data_medians(df):
    """
    获取数据的中位数，用于预测时填补缺失值

    Args:
        df: 训练数据DataFrame

    Returns:
        中位数字典
    """
    medians = {}

    # 胎心中位数（按标签分类）
    normal_heart = df[df["标签"] == 0]["胎心"][df[df["标签"] == 0]["胎心"] > 0].median()
    abnormal_heart = df[df["标签"] == 1]["胎心"][df[df["标签"] == 1]["胎心"] > 0].median()
    medians['胎心正常中位数'] = float(normal_heart) if not np.isnan(normal_heart) else 0.5
    medians['胎心异常中位数'] = float(abnormal_heart) if not np.isnan(abnormal_heart) else 0.5

    # 其他特征中位数
    for col in FEATURE_COLS:
        if col == "胎心":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = df[col][df[col] > 0].median()
            medians[col] = float(median_val) if not np.isnan(median_val) else 0.5

    return medians

# 全局数据中位数
_data_medians = None

def set_data_medians(medians):
    """设置数据中位数"""
    global _data_medians
    _data_medians = medians

def preprocess_single(data_dict):
    """
    预处理单个样本数据

    Args:
        data_dict: 包含特征值的字典

    Returns:
        预处理后的特征数组
    """
    if _data_medians is None:
        raise ValueError("数据中位数未初始化，请先调用set_data_medians")
    if _global_scaler is None:
        raise ValueError("scaler未初始化，请先调用set_scaler")

    df = pd.DataFrame([data_dict])

    # 强制数值化
    df = df.apply(pd.to_numeric, errors='coerce')

    # 确保所有特征列都存在
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0

    # 胎心填补：根据预测结果（这里先用正常中位数）
    if pd.api.types.is_numeric_dtype(df["胎心"]):
        df["胎心"] = df["胎心"].replace(0, np.nan)
        if df["胎心"].isna().any():
            df["胎心"] = _data_medians.get('胎心正常中位数', 0.5)

    # 其他缺失值填补
    for col in FEATURE_COLS:
        if col == "胎心":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if col not in SKIP_COLS:
                df[col] = df[col].replace(0, np.nan)
            df[col] = df[col].fillna(_data_medians.get(col, 0.5))

    return df[FEATURE_COLS].values

def preprocess_batch(df):
    """
    批量预处理数据（与训练时保持一致）

    Args:
        df: 输入的DataFrame

    Returns:
        预处理后的特征数组
    """
    if _data_medians is None:
        raise ValueError("数据中位数未初始化，请先调用set_data_medians")
    if _global_scaler is None:
        raise ValueError("scaler未初始化，请先调用set_scaler")

    df = df.copy()

    # 强制数值化
    df = df.apply(pd.to_numeric, errors='coerce')

    # 确保所有特征列都存在
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0

    # 如果没有标签列，默认为0（正常）
    if "标签" not in df.columns:
        df["标签"] = 0

    y = df["标签"].values

    # 胎心填补（与训练时保持一致）
    feature_cols_for_heart = ["年龄", "em", "ET天", "胚芽", "卵黄囊", "孕囊长", "孕囊均值"]
    normal = df[y == 0]
    abnormal = df[y == 1]

    # 正常样本：线性回归填补
    train_data = normal[normal["胎心"] > 0]
    test_data = normal[normal["胎心"] <= 0]

    if len(train_data) > 0 and len(test_data) > 0:
        lr = LinearRegression()
        lr.fit(train_data[feature_cols_for_heart], train_data["胎心"])
        pred = lr.predict(test_data[feature_cols_for_heart])
        df.loc[test_data.index, "胎心"] = pred

    # 异常样本：随机抽样填补
    valid_values = abnormal[abnormal["胎心"] > 0]["胎心"]
    if len(valid_values) > 0:
        missing_idx = abnormal[abnormal["胎心"] <= 0].index
        if len(missing_idx) > 0:
            sampled = np.random.choice(valid_values, size=len(missing_idx), replace=True)
            df.loc[missing_idx, "胎心"] = sampled

    # 使用全局中位数填补剩余缺失值
    for col in df.columns:
        if col == "标签":
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            if col not in SKIP_COLS:
                df[col] = df[col].replace(0, np.nan)
            df[col] = df[col].fillna(_data_medians.get(col, 0.5))

    return df[FEATURE_COLS].values

def load_model(ckpt_path=None):
    """
    加载训练好的模型

    Args:
        ckpt_path: checkpoint路径，默认使用配置中的路径

    Returns:
        加载好的模型
    """
    if ckpt_path is None:
        ckpt_path = MODEL_PATH

    input_dim = len(FEATURE_COLS)
    model = Net(input_dim)

    param_dict = load_checkpoint(ckpt_path)
    load_param_into_net(model, param_dict)
    model.set_train(False)

    return model

def predict_single(data_dict, model=None, ckpt_path=None):
    """
    单个样本预测

    Args:
        data_dict: 包含特征值的字典
        model: 预加载的模型（可选）
        ckpt_path: checkpoint路径（可选）

    Returns:
        预测结果字典
    """
    if model is None:
        model = load_model(ckpt_path)

    X = preprocess_single(data_dict)
    X_scaled = _global_scaler.transform(X).astype(np.float32)

    # 预测 - 使用 MindSpore 的 Sigmoid 算子，更稳定
    model.set_train(False)
    logit_tensor = model(Tensor(X_scaled))
    prob_tensor = ops.Sigmoid()(logit_tensor)
    prob = prob_tensor.asnumpy()[0][0]

    pred = 1 if prob > 0.5 else 0

    return {
        "prediction": int(pred),
        "probability": float(prob)
    }

def predict_batch(df, model=None, ckpt_path=None):
    """
    批量预测

    Args:
        df: 输入的DataFrame
        model: 预加载的模型（可选）
        ckpt_path: checkpoint路径（可选）

    Returns:
        预测结果列表
    """
    if model is None:
        model = load_model(ckpt_path)

    X = preprocess_batch(df)
    X_scaled = _global_scaler.transform(X).astype(np.float32)

    # 预测 - 使用 MindSpore 的 Sigmoid 算子
    model.set_train(False)
    logits_tensor = model(Tensor(X_scaled))
    probs_tensor = ops.Sigmoid()(logits_tensor)
    probs = probs_tensor.asnumpy().flatten()
    preds = (probs > 0.5).astype(int)

    results = []
    for i, (pred, prob) in enumerate(zip(preds, probs)):
        results.append({
            "index": int(i),
            "prediction": int(pred),
            "probability": float(prob)
        })

    return results