import mindspore.nn as nn

class Net(nn.Cell):
    """改进的胚胎预测模型"""
    def __init__(self, input_dim):
        super(Net, self).__init__()
        # 第一层
        self.fc1 = nn.Dense(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(p=0.4)

        # 第二层
        self.fc2 = nn.Dense(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(p=0.3)

        # 第三层
        self.fc3 = nn.Dense(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(p=0.2)

        # 第四层
        self.fc4 = nn.Dense(32, 16)
        self.bn4 = nn.BatchNorm1d(16)
        self.relu4 = nn.ReLU()

        # 输出层
        self.fc5 = nn.Dense(16, 1)

    def construct(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.dropout3(x)

        x = self.fc4(x)
        x = self.bn4(x)
        x = self.relu4(x)

        x = self.fc5(x)
        return x