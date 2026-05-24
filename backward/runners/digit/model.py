import mindspore.nn as nn
from mindspore.common.initializer import TruncatedNormal

def weight_variable():
    return TruncatedNormal(0.02)

class LeNet5(nn.Cell):

    def __init__(
            self,
            activation="relu",
            dropout=True
    ):
        super(LeNet5, self).__init__()

        self.conv1 = nn.Conv2d(
            1,
            6,
            5,
            weight_init=weight_variable()
        )

        self.conv2 = nn.Conv2d(
            6,
            16,
            5,
            weight_init=weight_variable()
        )

        self.fc1 = nn.Dense(16 * 8 * 8, 120)
        self.fc2 = nn.Dense(120, 84)
        self.fc3 = nn.Dense(84, 10)

        self.pool = nn.MaxPool2d(2, 2)

        self.flatten = nn.Flatten()

        if activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Sigmoid()

        self.use_dropout = dropout

        if dropout:
            self.dropout = nn.Dropout(p=0.5)

    def construct(self, x):

        x = self.pool(
            self.activation(
                self.conv1(x)
            )
        )

        x = self.pool(
            self.activation(
                self.conv2(x)
            )
        )

        x = self.flatten(x)

        x = self.activation(self.fc1(x))

        if self.use_dropout:
            x = self.dropout(x)

        x = self.activation(self.fc2(x))

        x = self.fc3(x)

        return x