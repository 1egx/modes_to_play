import os

# 路径配置
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(CURRENT_DIR))
DATA_DIR = os.path.join(ROOT_DIR,'runners','embryo')

MODEL_PATH = os.path.join(DATA_DIR, 'model.ckpt')

# 特征列配置（必须与训练时Excel读取的顺序一致）
# 训练时use_cols按字母顺序排列后的实际读取顺序
FEATURE_COLS = [
    "年龄", "em", "助孕方式", "ET天", "胚芽", "卵黄囊",
    "胎心", "Ⅲ线_Ⅰ", "Ⅲ线_Ⅱ", "Ⅲ线_Ⅱ-Ⅲ",
    "Ⅲ线_Ⅲ", "Ⅲ线_有积液", "Ⅲ线_欠清", "孕囊长", "孕囊均值"
]

SKIP_COLS = [
    "Ⅲ线_Ⅰ", "Ⅲ线_Ⅱ", "Ⅲ线_Ⅱ-Ⅲ",
    "Ⅲ线_Ⅲ", "Ⅲ线_有积液", "Ⅲ线_欠清",
    "助孕方式"
]

# 标签配置
LABEL_COL = "标签"
LABEL_NAMES = {0: "正常", 1: "流产"}