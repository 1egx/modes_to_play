import os
import cv2
import sys
import torch
import numpy as np
from ultralytics import YOLO
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，避免显示窗口
import matplotlib.pyplot as plt

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from .config import CFG
from .model import YOLOGuidedSegmentationModel
from .yolo_detect import YOLODetector
from .utils import post_process_mask, tta_predict

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
yolo_model_path = os.path.join(current_dir, 'yolo_best.pt')
seg_checkpoint_path = os.path.join(current_dir, 'seg_best.pt')

predictor = None

def load_models():
    global predictor
    if predictor is None:
        predictor = Predictor(yolo_model_path, seg_checkpoint_path, CFG.device)

class YOLOFeatureExtractor:
    """从YOLO模型提取中间层特征"""
    def __init__(self, model_path, device = CFG.device):
        self.device = device
        self.model = YOLO(model_path)
        self.torch_model = self.model.model
        self.torch_model.to(device)
        self.torch_model.eval()

        self.feature_layers = CFG.yolo_feature_layers
        self.features = {}
        self._register_hooks()

    def _register_hooks(self):
        for name, module in self.torch_model.named_modules():
            if name in self.feature_layers:
                module.register_forward_hook(self._get_hook(name))

    def _get_hook(self, name):
        def hook(module, input, output):
            self.features[name] = output
        return hook

    def extract_features(self, img_tensor):
        self.features = {}
        with torch.no_grad():
            _ = self.torch_model(img_tensor)
        return self.features.copy()

class Predictor:
    def __init__(self, yolo_model_path, seg_checkpoint_path, device=CFG.device):
        self.device = device

        print('加载YOLO检测器...')
        self.yolo_detector = YOLODetector(
            model_path=yolo_model_path,
            conf_threshold=0.25,
            device=device
        )

        print('加载YOLO特征提取器...')
        self.yolo_extractor = YOLOFeatureExtractor(yolo_model_path, device)

        print(f'加载分割模型: {seg_checkpoint_path}')
        self.seg_model = YOLOGuidedSegmentationModel().to(device)
        checkpoint = torch.load(seg_checkpoint_path, map_location=device)
        best_score = checkpoint.get('best', 0)
        print(f'模型miou: {best_score:.4f}')
        self.seg_model.load_state_dict(checkpoint['model'])
        self.seg_model.eval()

        self.cls_colors_rgb = {
            "benign": (0, 255, 0),      # RGB: 绿色
            "malignant": (255, 0, 0),    # RGB: 红色
            "normal": (0, 0, 255)        # RGB: 蓝色
        }

        self.cls_colors_bgr = {
            "benign": (0, 255, 0),      # BGR: 绿色
            "malignant": (0, 0, 255),    # BGR: 红色
            "normal": (255, 0, 0)        # BGR: 蓝色
        }

        print('预测器初始化完成\n')

    def preprocess_for_yolo(self, img_bgr):
        """将BGR图像预处理为YOLO特征提取所需的RGB张量"""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (CFG.yolo_input_size, CFG.yolo_input_size))
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        return img_tensor

    def predict_mask_for_bbox(self, img_bgr, bbox):
        """为指定bbox预测分割mask"""
        original_h, original_w = img_bgr.shape[:2]

        # 读取灰度图
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # CLAHE增强
        clahe = cv2.createCLAHE(2.0, (8, 8))
        img_gray = clahe.apply(img_gray)

        # ROI裁剪（使用检测框，扩展1.2倍）
        x1, y1, x2, y2 = bbox
        scale = 1.2
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        new_w = max(int(w * scale), 64)
        new_h = max(int(h * scale), 64)
        x1 = int(cx - new_w / 2)
        y1 = int(cy - new_h / 2)
        x2 = int(cx + new_w / 2)
        y2 = int(cy + new_h / 2)

        # 边界裁剪（防越界）
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(original_w, x2)
        y2 = min(original_h, y2)

        # 裁剪ROI
        roi_gray = img_gray[y1:y2, x1:x2]
        if roi_gray.size == 0:
            return np.zeros((original_h, original_w), dtype=np.uint8)
        roi_h, roi_w = roi_gray.shape

        # 转tensor
        img_tensor = torch.from_numpy(
            cv2.resize(roi_gray, (CFG.img_size, CFG.img_size))
        ).unsqueeze(0).unsqueeze(0).float().to(self.device) / 255.0

        # 分割预测
        with torch.no_grad():
            if CFG.use_tta:
                pred = tta_predict(self.seg_model, img_tensor)
            else:
                pred, _ = self.seg_model(img_tensor, None, return_presence=True)

        # 后处理
        pred_mask = torch.sigmoid(pred) > 0.5
        pred_mask_np = pred_mask.cpu().numpy()[0, 0].astype(np.uint8)
        if CFG.post_process:
            pred_mask_np = post_process_mask(pred_mask_np, CFG.min_area_threshold)

        # 还原到ROI尺寸
        pred_mask_resized = cv2.resize(pred_mask_np, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)

        # 创建全图mask
        full_mask = np.zeros((original_h, original_w), dtype=np.uint8)
        full_mask[y1:y2, x1:x2] = pred_mask_resized

        return full_mask

    def predict(self, img_path:str):
        """
        预测单张图像

        Args:
            img_path: 输入图像路径

        Returns:
            result_overlay: 可视化结果图像（RGB格式）
            pred_cls: 预测类别
            combined_mask: 合并的预测mask
        """
        print(f'预测图像: {img_path}')

        # 读取图像
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise ValueError(f'无法读取图像: {img_path}')

        original_h, original_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # ===== 1. YOLO检测（分类） =====
        yolo_result = self.yolo_detector.detect_single(img_path)
        pred_cls = yolo_result['primary_prediction']['class']
        pred_conf = yolo_result['primary_prediction']['confidence']
        detections = yolo_result['all_detections']

        print(f'分类结果: {pred_cls}')
        if pred_cls != 'normal':
            print(f'  置信度: {pred_conf:.4f}')
            print(f'  检测框数量: {len(detections)}')
            for i, det in enumerate(detections):
                print(f'  框{i+1}: {det["class"]} ({det["confidence"]:.3f})')
        else:
            print(f'  未检测到肿瘤区域')

        # ===== 2. 为每个检测框单独分割并合并mask =====
        combined_mask = None

        if pred_cls != 'normal' and len(detections) > 0:
            print(f'\n为每个检测框单独分割并合并...')
            combined_mask = np.zeros((original_h, original_w), dtype=np.uint8)

            for i, det in enumerate(detections):
                if det['class'] in ['benign', 'malignant']:
                    print(f'  框{i+1} ({det["class"]}): 预测分割...')
                    mask = self.predict_mask_for_bbox(img_bgr, det['bbox'])
                    combined_mask = np.maximum(combined_mask, mask)

            print(f'分割完成，总肿瘤区域: {combined_mask.sum()} 像素')
        else:
            # normal类别或无检测框，生成全黑mask
            print(f'normal类别，生成全黑mask')
            combined_mask = np.zeros((original_h, original_w), dtype=np.uint8)

        # ===== 3. 可视化 =====
        result_overlay = self._visualize(
            img_rgb, pred_cls, detections, combined_mask, original_w, original_h
        )

        return result_overlay, pred_cls, combined_mask

    def _visualize(self, img_rgb, pred_cls, detections, mask_binary, original_w, original_h):
        """可视化预测结果"""
        overlay = img_rgb.copy()

        # 绘制分割mask（红色半透明）- 先画mask再画框，防止框被覆盖
        if mask_binary is not None and mask_binary.sum() > 0:
            mask_colored = np.zeros_like(overlay, dtype=np.uint8)
            # 红色mask（RGB格式）
            mask_colored[:, :, 0] = (mask_binary * 255).astype(np.uint8)  # R通道
            mask_colored[:, :, 1] = 0                                      # G通道
            mask_colored[:, :, 2] = 0                                      # B通道
            overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)

        # 绘制YOLO检测框（在mask之上）
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            cls_name = det['class']
            conf = det['confidence']

            # 选择颜色（RGB格式）
            if cls_name == 'benign':
                color_rgb = (0, 255, 0)      # 绿色
            elif cls_name == 'malignant':
                color_rgb = (255, 0, 0)      # 红色
            else:
                continue

            cv2.rectangle(overlay, (x1, y1), (x2, y2), color_rgb,thickness=1)

            # 绘制标签
            label = f"{cls_name}: {conf:.3f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)[0]

            cv2.putText(overlay, label,
                       (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, color_rgb, 1)

        # 标题文字
        if pred_cls == 'normal':
            title = "Result: Normal"
            title_color = (0, 0, 255)  # RGB: 蓝色
        elif pred_cls == 'benign':
            title = "Result: Benign"
            title_color = (0, 255, 0)  # RGB: 绿色
        elif pred_cls == 'malignant':
            title = "Result: Malignant"
            title_color = (255, 0, 0)  # RGB: 红色
        else:
            title = f"Result: {pred_cls}"
            title_color = (255, 255, 255)

        # 主标题
        cv2.putText(overlay, title, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, title_color, 2, cv2.LINE_AA)

        return overlay

    def save_results(self, result_overlay, combined_mask, pred_cls, output_path, mask_output_path=None):
        """保存结果"""
        # 保存可视化结果
        plt.figure(figsize=(12, 10))
        plt.imshow(result_overlay)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'可视化结果保存至: {output_path}')

        # 保存黑白mask
        if mask_output_path is not None and combined_mask is not None:
            cv2.imwrite(mask_output_path, combined_mask * 255)
            print(f'黑白mask保存至: {mask_output_path}')

def run_breast(input_path, output_path, mask_output_path=None):
    print("进入 run_breast")
    global predictor
    load_models()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_overlay, pred_cls, combined_mask = predictor.predict(input_path)
    if mask_output_path is not None:
        predictor.save_results(
            result_overlay=result_overlay,
            combined_mask=combined_mask,
            pred_cls=pred_cls,
            output_path=output_path,
            mask_output_path=mask_output_path
        )
    else:
        predictor.save_results(
            result_overlay=result_overlay,
            combined_mask=None,
            pred_cls=pred_cls,
            output_path=output_path,
            mask_output_path=None
        )