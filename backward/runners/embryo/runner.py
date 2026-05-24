import os
import pickle
import tempfile
import numpy as np

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 胚胎训练文件夹路径
embryo_train_dir = os.path.join(os.path.dirname(current_dir),'embryo')

predictor = None

def load_models():
    global predictor
    if predictor is None:
        predictor = EmbryoPredictor()

class EmbryoPredictor:
    def __init__(self):
        self.current_dir = current_dir
        from .predict import load_model, predict_single, predict_batch, set_scaler, set_data_medians, get_data_medians
        from sklearn.preprocessing import StandardScaler

        self.load_model_fn = load_model
        self.predict_single_fn = predict_single
        self.predict_batch_fn = predict_batch
        self.model = None

        # 加载训练时保存的scaler参数
        scaler = StandardScaler()
        scaler_path = os.path.join(embryo_train_dir, "scaler_params.pkl")
        print(f"尝试加载scaler参数: {scaler_path}")
        if os.path.exists(scaler_path):
            with open(scaler_path, "rb") as f:
                scaler_params = pickle.load(f)
            scaler.mean_ = np.array(scaler_params['mean'])
            scaler.scale_ = np.array(scaler_params['scale'])
            print(f"已加载scaler参数: mean shape={scaler.mean_.shape}, scale shape={scaler.scale_.shape}")
        else:
            # 如果没有保存的scaler，使用默认初始化
            scaler.mean_ = np.array([0.5] * 15)
            scaler.scale_ = np.array([1.0] * 15)
            print("警告: 未找到scaler_params.pkl，使用默认值")

        self.scaler = scaler
        set_scaler(scaler)  # 设置到predict模块

        # 加载训练时保存的数据统计（数据中位数）
        medians_path = os.path.join(embryo_train_dir, "data_medians.pkl")
        if os.path.exists(medians_path):
            with open(medians_path, "rb") as f:
                data_medians = pickle.load(f)
            set_data_medians(data_medians)
            print(f"已加载数据中位数: 胎心正常={data_medians.get('胎心正常中位数', 0):.4f}, 胎心异常={data_medians.get('胎心异常中位数', 0):.4f}")
        else:
            # 使用默认统计值
            default_medians = {
                '胎心正常中位数': 0.5,
                '胎心异常中位数': 0.5,
            }
            for col in [
                "年龄", "em", "ET天", "胚芽", "卵黄囊", "孕囊长", "孕囊均值"
            ]:
                default_medians[col] = 0.5
            set_data_medians(default_medians)
            print("警告: 未找到data_medians.pkl，使用默认值")

        print('胚胎预测器初始化完成')

    def ensure_model_loaded(self, ckpt_path=None):
        """确保模型已加载"""
        if self.model is None:
            self.model = self.load_model_fn(ckpt_path)

    def predict_single(self, data_dict, ckpt_path=None):
        """
        预测单个样本

        Args:
            data_dict: 包含特征值的字典
            ckpt_path: checkpoint路径（可选）

        Returns:
            预测结果字典
        """
        print(f'预测单个样本')
        self.ensure_model_loaded(ckpt_path)

        result = self.predict_single_fn(
            data_dict,
            model=self.model,
            ckpt_path=ckpt_path
        )

        print(f'预测结果: {"正常" if result["prediction"]==0 else "流产"} (概率: {result["probability"]:.4f})')
        return result

    def predict_batch(self, df, ckpt_path=None):
        """
        批量预测

        Args:
            df: 输入的DataFrame
            ckpt_path: checkpoint路径（可选）

        Returns:
            预测结果列表
        """
        print(f'批量预测，样本数: {len(df)}')
        self.ensure_model_loaded(ckpt_path)

        results = self.predict_batch_fn(
            df,
            model=self.model,
            ckpt_path=ckpt_path
        )

        print(f'预测完成，结果数: {len(results)}')
        return results

    def predict_from_excel(self, file_path, ckpt_path=None):
        """
        从Excel文件进行批量预测

        Args:
            file_path: Excel文件路径
            ckpt_path: checkpoint路径（可选）

        Returns:
            包含原始数据和预测结果的DataFrame
        """
        import pandas as pd

        from .config import FEATURE_COLS

        df = pd.read_excel(file_path)

        # 确保包含必要的特征列
        missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Excel文件缺少必要的特征列: {missing_cols}")

        # 进行预测
        results = self.predict_batch(df, ckpt_path)

        # 将预测结果添加到原始数据中
        df['预测结果'] = [r['prediction'] for r in results]
        df['预测概率'] = [r['probability'] for r in results]

        return df

def run_embryo_single(data_dict, ckpt_path=None):
    """运行单个样本预测"""
    print("进入 run_embryo_single")
    global predictor
    load_models()
    return predictor.predict_single(data_dict, ckpt_path)

def run_embryo_batch(df, ckpt_path=None):
    """运行批量预测"""
    print("进入 run_embryo_batch")
    global predictor
    load_models()
    return predictor.predict_batch(df, ckpt_path)

def run_embryo_excel(file_path, ckpt_path=None):
    """从Excel文件运行批量预测"""
    print("进入 run_embryo_excel")
    global predictor
    load_models()
    return predictor.predict_from_excel(file_path, ckpt_path)