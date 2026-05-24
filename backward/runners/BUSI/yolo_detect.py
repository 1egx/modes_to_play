"""
YOLO检测程序 - 适配3类YOLO模型
"""

import os
import cv2
import numpy as np
import argparse
from ultralytics import YOLO
import matplotlib.pyplot as plt
import json
from datetime import datetime
from .config import CFG

class YOLODetector:
    def __init__(self, model_path, conf_threshold=0.25, device=CFG.device):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.device = device

        print(f'加载YOLO模型: {model_path}')
        self.model = YOLO(model_path)

        # 3类YOLO: 0=benign, 1=malignant, 2=normal
        self.yolo_cls_map = {0: "benign", 1: "malignant", 2: "normal"}
        self.cls_colors = {
            "benign": (0, 255, 0),      # 绿色
            "malignant": (255, 0, 0),   # 红色
            "normal": (0, 0, 255)       # 蓝色
        }

        print(f'检测器初始化完成')
        print(f'  置信度阈值: {conf_threshold}')
        print(f'  类别映射: {self.yolo_cls_map}')
    
    def detect_single(self, img_path):
        """检测单张图像"""
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f'无法读取图像: {img_path}')
        
        original_h, original_w = img.shape[:2]
        
        # 运行YOLO检测（显式指定与训练相同的输入尺寸）
        results = self.model.predict(img, conf=self.conf_threshold, imgsz=CFG.yolo_input_size, device=str(self.device), verbose=False)[0]
        
        detections = []
        
        if len(results.boxes) > 0:
            boxes = results.boxes
            
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                bbox = boxes.xyxy[i].cpu().numpy()
                
                # 只取0和1（YOLO只训练了这两类）
                if cls_id in self.yolo_cls_map:
                    cls_name = self.yolo_cls_map[cls_id]
                else:
                    continue  # 跳过未知类别
                
                detections.append({
                    'class': cls_name,
                    'class_id': cls_id,
                    'confidence': conf,
                    'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                    'bbox_normalized': [
                        bbox[0] / original_w,
                        bbox[1] / original_h,
                        bbox[2] / original_w,
                        bbox[3] / original_h
                    ]
                })
        
        # 按置信度排序
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        # 获取最高置信度的检测结果
        if detections:
            primary = detections[0]
        else:
            # 没有检测到任何目标
            primary = {
                'class': 'normal',
                'class_id': 2,  # 正常类别ID
                'confidence': 1.0,
                'bbox': [0, 0, original_w, original_h],
                'bbox_normalized': [0, 0, 1, 1]
            }
        
        return {
            'image_path': img_path,
            'original_size': (original_w, original_h),
            'primary_prediction': primary,
            'all_detections': detections,
            'num_detections': len(detections)
        }
    
    def analyze_dataset(self, img_dir, save_report=True):
        """分析整个数据集的YOLO检测结果"""
        # 数据集真实类别（3类）
        class_map = {'benign': 0, 'malignant': 1, 'normal': 2}
        reverse_map = {0: 'benign', 1: 'malignant', 2: 'normal'}
        
        # 混淆矩阵：真实 vs 预测（预测可能为benign, malignant, normal）
        confusion = np.zeros((3, 3), dtype=int)
        
        all_results = []
        
        for true_cls in class_map.keys():
            cls_folder = os.path.join(img_dir, true_cls)
            if not os.path.exists(cls_folder):
                continue
            
            files = os.listdir(cls_folder)
            images = [f for f in files if '_mask' not in f and f.endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f'\n分析 {true_cls}: {len(images)} 张图像')
            
            for img_name in images:
                img_path = os.path.join(cls_folder, img_name)
                
                try:
                    result = self.detect_single(img_path)
                    pred_cls = result['primary_prediction']['class']
                    pred_conf = result['primary_prediction']['confidence']
                    
                    true_id = class_map[true_cls]
                    pred_id = class_map.get(pred_cls, 2)  # 默认为normal
                    
                    confusion[true_id, pred_id] += 1
                    
                    all_results.append({
                        'image': img_path,
                        'true_class': true_cls,
                        'pred_class': pred_cls,
                        'confidence': pred_conf,
                        'correct': true_cls == pred_cls,
                        'has_detection': len(result['all_detections']) > 0
                    })
                    
                except Exception as e:
                    print(f'  失败: {img_name} - {e}')
        
        # 计算准确率
        accuracy = np.diag(confusion).sum() / confusion.sum() if confusion.sum() > 0 else 0
        
        print('\n' + '='*60)
        print('YOLO检测分析报告 (2类模型)')
        print('='*60)
        print(f'总图像数: {confusion.sum()}')
        print(f'整体准确率: {accuracy:.4f}')
        print('\n混淆矩阵:')
        print('           预测')
        print('           benign  malignant  normal')
        for i, cls in enumerate(['benign', 'malignant', 'normal']):
            print(f'{cls:10} {confusion[i, 0]:7d} {confusion[i, 1]:10d} {confusion[i, 2]:7d}')
        
        print('\n各类别准确率:')
        for i, cls in enumerate(['benign', 'malignant', 'normal']):
            if confusion[i].sum() > 0:
                acc = confusion[i, i] / confusion[i].sum()
                print(f'  {cls}: {acc:.4f} ({confusion[i, i]}/{confusion[i].sum()})')
        
        # 特别关注：malignant的检测情况
        malignant_results = [r for r in all_results if r['true_class'] == 'malignant']
        malignant_missed = [r for r in malignant_results if not r['has_detection']]
        malignant_wrong = [r for r in malignant_results if r['has_detection'] and r['pred_class'] != 'malignant']
        
        print(f'\nmalignant 检测分析:')
        print(f'  总数: {len(malignant_results)}')
        print(f'  完全漏检(YOLO无框): {len(malignant_missed)}')
        print(f'  误检为其他: {len(malignant_wrong)}')
        
        if len(malignant_missed) > 0:
            print(f'\n  漏检样本(前10个):')
            for r in malignant_missed[:10]:
                print(f'    {os.path.basename(r["image"])}')
        
        if save_report:
            report_path = os.path.join(img_dir, 'yolo_analysis_report.json')
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'model_type': '2-class (benign, malignant)',
                    'confusion_matrix': confusion.tolist(),
                    'accuracy': float(accuracy),
                    'per_class_accuracy': {
                        cls: float(confusion[i, i] / confusion[i].sum()) if confusion[i].sum() > 0 else 0
                        for i, cls in enumerate(['benign', 'malignant', 'normal'])
                    },
                    'malignant_stats': {
                        'total': len(malignant_results),
                        'missed': len(malignant_missed),
                        'misclassified': len(malignant_wrong)
                    }
                }, f, indent=2)
            print(f'\n报告保存至: {report_path}')
        
        return confusion, accuracy, all_results
    
    def visualize(self, img_path, result, save_path=None, show_all_boxes=True):
        """可视化检测结果"""
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        overlay = img.copy()
        
        detections = result['all_detections'] if show_all_boxes else []
        if result['primary_prediction']['class'] != 'normal' and not detections:
            detections = [result['primary_prediction']]
        
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            cls_name = det['class']
            conf = det['confidence']
            color = self.cls_colors.get(cls_name, (255, 255, 255))
            
            thickness = 3 if i == 0 else 2
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
            
            label = f"{cls_name}: {conf:.3f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            cv2.rectangle(overlay, 
                         (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0] + 10, y1), 
                         color, -1)
            
            cv2.putText(overlay, label, 
                       (x1 + 5, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        primary = result['primary_prediction']
        summary = f"Result: {primary['class']}"
        if primary['class'] != 'normal':
            summary += f" ({primary['confidence']:.3f})"
        cv2.putText(overlay, summary, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        if save_path:
            plt.figure(figsize=(12, 10))
            plt.imshow(overlay)
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f'  可视化保存至: {save_path}')
        
        return overlay


def main():
    parser = argparse.ArgumentParser(description='YOLO超声图像检测 (2类模型)')
    parser.add_argument('--model', type=str, default='./yolo_best.pt', 
                       help='YOLO模型路径')
    parser.add_argument('--input', type=str, required=True, help='输入图像路径或目录')
    parser.add_argument('--output', type=str, default='./yolo_results', help='输出目录')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--analyze', action='store_true', help='分析模式：分析整个数据集')
    parser.add_argument('--save_viz', action='store_true', help='保存可视化结果')
    
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    detector = YOLODetector(args.model, conf_threshold=args.conf)
    
    if args.analyze:
        print('\n' + '='*60)
        print('YOLO数据集分析模式 (2类模型)')
        print('='*60)
        detector.analyze_dataset(args.input, save_report=True)
        
    elif os.path.isfile(args.input):
        print(f'\n检测图像: {args.input}')
        result = detector.detect_single(args.input)
        
        primary = result['primary_prediction']
        print(f'\n检测结果:')
        print(f'  类别: {primary["class"]}')
        if primary['class'] != 'normal':
            print(f'  置信度: {primary["confidence"]:.4f}')
            print(f'  Bbox: {primary["bbox"]}')
        else:
            print(f'  (未检测到目标，判定为normal)')
        
        if args.save_viz:
            base_name = os.path.splitext(os.path.basename(args.input))[0]
            save_path = os.path.join(args.output, f'{base_name}_yolo_detect.png')
            detector.visualize(args.input, result, save_path)
        
    elif os.path.isdir(args.input):
        print(f'\n批量检测目录: {args.input}')
        
        img_extensions = ['.png', '.jpg', '.jpeg']
        img_paths = []
        for root, dirs, files in os.walk(args.input):
            for file in files:
                if any(file.lower().endswith(ext) for ext in img_extensions):
                    img_paths.append(os.path.join(root, file))
        
        results = []
        for i, img_path in enumerate(img_paths):
            print(f'检测 {i+1}/{len(img_paths)}: {os.path.basename(img_path)}')
            try:
                result = detector.detect_single(img_path)
                results.append(result)
                if args.save_viz:
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    save_path = os.path.join(args.output, f'{base_name}_yolo_detect.png')
                    detector.visualize(img_path, result, save_path)
            except Exception as e:
                print(f'  失败: {e}')
        
        # 统计
        class_counts = {'benign': 0, 'malignant': 0, 'normal': 0}
        for r in results:
            cls = r['primary_prediction']['class']
            class_counts[cls] = class_counts.get(cls, 0) + 1
        
        print(f'\n检测统计:')
        for cls, count in class_counts.items():
            print(f'  {cls}: {count}')
    
    else:
        print(f'输入路径不存在: {args.input}')


if __name__ == '__main__':
    main()