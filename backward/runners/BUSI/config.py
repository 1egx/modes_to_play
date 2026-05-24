import torch
import os

class CFG:
    # 数据配置
    data_dir = './data/BUSI'
    img_size = 512
    num_classes = 3
    
    # 训练配置
    batch_size = 4
    epochs = 200
    lr = 5e-5  # 从 1e-4 降低到 5e-5，避免过拟合
    train_ratio = 0.8
    yolo_path = "./yolo_best.pt"
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    save_dir = './checkpoints'
    
    # 早停配置
    early_stop_patience = 20
    early_stop_delta = 1e-5
    
    # 断点续训
    resume = True
    
    # YOLO引导配置
    yolo_guidance_type = 'feature'
    yolo_feature_layers = ['model.2', 'model.4', 'model.6']
    freeze_yolo_branch = False
    feature_fusion_mode = 'concat'
    yolo_input_size = 640
    yolo_num_classes = 2
    yolo_cls_map = {0: "benign", 1: "malignant"}
    
    # Focal Loss 配置（自适应处理类别不平衡）
    focal_alpha = 0.25      # 基础类别平衡参数
    focal_gamma = 2.0       # 困难样本聚焦参数
    
    # 轻微类别偏置（可选，给malignant稍高的alpha）
    focal_class_alpha = {
        0: 0.25,   # benign
        1: 0.30,   # malignant - 轻微偏置
        2: 0.20    # normal
    }
    
    # 损失权重
    loss_weights = {
        'focal': 0.3,
        'dice': 0.4,
        'iou': 0.3
    }
    
    # 预测阈值（malignant降低阈值提高召回）
    class_thresholds = {
        0: 0.5,   # benign
        1: 0.4,   # malignant - 降低阈值
        2: 0.5    # normal
    }
    
    # 验证时使用TTA，可以稳定提升mIoU
    use_tta = True
    tta_modes = ['h', 'v']

    # 分割损失权重（优化权重分配）
    use_contour_loss = True
    bce_weight = 0.25
    dice_weight = 0.45
    contour_weight = 0.25
    presence_weight = 0.05
    
    # 边界损失权重（更精细的边界）
    boundary_weight_start = 0.02
    boundary_weight_max = 0.08

    # 后处理配置
    post_process = True
    min_area_threshold = 50

    use_augmentation = True