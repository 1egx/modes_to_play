import os

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))

predictor = None

def load_models():
    global predictor
    if predictor is None:
        predictor = DigitPredictor()

class DigitPredictor:
    def __init__(self):
        self.current_dir = current_dir
        print('手写数字识别预测器初始化完成\n')

    def predict(self, image_path: str, ckpt_path: str = None):
        """
        预测单张图像

        Args:
            image_path: 输入图像路径
            ckpt_path: 模型checkpoint路径（可选）

        Returns:
            result: 预测结果字典，包含预测的数字和每个类别的概率
        """
        print(f'预测图像: {image_path}')

        from .predict import predict as digit_predict

        # 使用默认或指定的ckpt路径
        if ckpt_path is None:
            ckpt_path = os.path.join(os.path.dirname(current_dir),
                                     'CE_Batch_ReLU_Dropout_best.ckpt')

        result = digit_predict(image_path, ckpt_path)

        print(f'预测结果: {result["predict"]}')

        return result

def run_digit(input_path: str, ckpt_path: str = None):
    print("进入 run_digit")
    global predictor
    load_models()
    return predictor.predict(input_path, ckpt_path)