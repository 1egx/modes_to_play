import os

# =========================
# 路径配置
# =========================

TRAIN_PATH = "./MNIST_Data/train"
TEST_PATH = "./MNIST_Data/test"

CHECKPOINT_DIR = "./checkpoints"
RESULT_DIR = "./results"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# =========================
# 训练配置
# =========================

EPOCHS = 3

LEARNING_RATE = 0.01

MOMENTUM = 0.9

NUM_CLASSES = 10

IMAGE_SIZE = 32

# =========================
# 实验配置
# =========================

EXPERIMENTS = [

    # {
    #     "name": "CE_Batch_ReLU_Dropout",
    #     "loss": "ce",
    #     "batch_size": 32,
    #     "activation": "relu",
    #     "dropout": True
    # },

    # {
    #     "name": "MSE_Batch_ReLU_Dropout",
    #     "loss": "mse",
    #     "batch_size": 32,
    #     "activation": "relu",
    #     "dropout": True
    # },

    # {
    #     "name": "CE_NoBatch_ReLU_Dropout",
    #     "loss": "ce",
    #     "batch_size": 1,
    #     "activation": "relu",
    #     "dropout": True
    # },

    # {
    #     "name": "CE_Batch_Sigmoid_Dropout",
    #     "loss": "ce",
    #     "batch_size": 32,
    #     "activation": "sigmoid",
    #     "dropout": True
    # },

    # {
    #     "name": "CE_Batch_ReLU_NoDropout",
    #     "loss": "ce",
    #     "batch_size": 32,
    #     "activation": "relu",
    #     "dropout": False
    # },
    {
        "name": "CE_NoBatch_ReLU_Dropout_SGD",
        "loss": "ce",
        "batch_size": 1,
        "activation": "relu",
        "dropout": True
    },
]