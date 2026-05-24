import torch
import numpy as np
import cv2
from sklearn.metrics import f1_score


def calc_iou_from_files(pred_path, target_path):
    """
    传入预测mask路径和目标mask路径（可以是单个路径或列表），计算IoU

    Args:
        pred_path: 预测mask路径（单个）
        target_path: 目标mask路径（单个或列表）

    Returns:
        IoU值
    """
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    if pred is None:
        raise ValueError(f"无法读取预测图像: {pred_path}")

    # 统一处理目标mask为列表
    if isinstance(target_path, str):
        target_paths = [target_path]
    else:
        target_paths = target_path

    # 合并所有目标mask
    combined_target = None
    for path in target_paths:
        target = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if target is None:
            print(f"警告: 无法读取目标图像: {path}，跳过")
            continue

        # 转二值
        target_binary = (target > 127).astype(np.uint8)

        # 确保尺寸一致
        if pred.shape != target_binary.shape:
            target_binary = cv2.resize(target_binary, (pred.shape[1], pred.shape[0]))

        # 合并mask
        if combined_target is None:
            combined_target = target_binary
        else:
            combined_target = cv2.bitwise_or(combined_target, target_binary)

    if combined_target is None:
        return 0.0

    # 转二值并确保二维
    pred_binary = (pred > 127).astype(np.float32)
    target_binary = combined_target.astype(np.float32)

    # 移除多余的维度
    if pred_binary.ndim > 2:
        pred_binary = pred_binary.squeeze()
    if target_binary.ndim > 2:
        target_binary = target_binary.squeeze()

    # 计算IoU
    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection

    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou


def calc_f1(preds, labels):
    preds = torch.argmax(preds, dim=1).cpu().numpy()
    labels = labels.cpu().numpy()
    f1_each = f1_score(labels, preds, average=None)
    f1_macro = f1_score(labels, preds, average="macro")
    return f1_each, f1_macro


def calc_iou(pred, target):
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum((1, 2, 3))
    union = (pred + target).sum((1, 2, 3)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean().item()


def calc_dice(pred, target):
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum((1, 2, 3))
    union = pred.sum((1, 2, 3)) + target.sum((1, 2, 3))
    dice = (2 * intersection + 1e-6) / (union + 1e-6)
    return dice.mean().item()


def calc_segmentation_metrics(pred, target):
    """计算分割的各种指标"""
    pred = (torch.sigmoid(pred) > 0.5).float()
    
    intersection = (pred * target).sum()
    union = (pred + target).sum() - intersection
    
    tp = intersection
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()
    
    iou = (intersection + 1e-6) / (union + 1e-6)
    dice = (2 * intersection + 1e-6) / (pred.sum() + target.sum() + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    
    return {
        'iou': iou.item(),
        'dice': dice.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'f1': f1.item()
    }


def post_process_mask(pred_mask, min_area=50, kernel_size=3):
    """
    后处理分割mask：形态学操作 + 连通域过滤
    """
    # 二值化
    pred_mask = (pred_mask > 0.5).astype(np.uint8)
    
    # 形态学开运算去除小噪声
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_OPEN, kernel)
    
    # 形态学闭运算填充小孔
    pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_CLOSE, kernel)
    
    # 连通域分析，过滤小区域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(pred_mask, connectivity=8)
    
    # 创建新的mask，只保留面积足够大的连通域
    filtered_mask = np.zeros_like(pred_mask)
    for i in range(1, num_labels):  # 跳过背景(0)
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            filtered_mask[labels == i] = 1
    
    return filtered_mask


def tta_predict(model, img_gray, img_rgb=None, yolo_extractor=None):
    """Test Time Augmentation"""
    model.eval()
    preds = []

    for flip in [None, "h", "v"]:
        x_gray = img_gray.clone()

        if flip == "h":
            x_gray = torch.flip(x_gray, dims=[3])
        elif flip == "v":
            x_gray = torch.flip(x_gray, dims=[2])

        # 提取YOLO特征（目前不使用）
        yolo_features = None
        if yolo_extractor is not None and img_rgb is not None:
            x_rgb = img_rgb.clone()
            if flip == "h":
                x_rgb = torch.flip(x_rgb, dims=[3])
            elif flip == "v":
                x_rgb = torch.flip(x_rgb, dims=[2])
            yolo_features, _ = yolo_extractor.extract_features(x_rgb)

        seg = model(x_gray, yolo_features)

        if flip == "h":
            seg = torch.flip(seg, dims=[3])
        elif flip == "v":
            seg = torch.flip(seg, dims=[2])

        preds.append(seg)

    return torch.mean(torch.stack(preds), dim=0)
