import cv2
import numpy as np
from PIL import Image

import mindspore as ms
from mindspore import Tensor

from mindspore.train.serialization import (
    load_checkpoint,
    load_param_into_net
)

from .model import LeNet5
from .utils import softmax

def preprocess_image(image_path):

    img = Image.open(image_path).convert("L")

    img = img.resize((32, 32))

    img = np.array(img).astype(np.float32)

    # 白底黑字转MNIST格式
    if img.mean() > 127:
        img = 255 - img

    img = img / 255.0

    img = (img - 0.1307) / 0.3081

    img = np.expand_dims(img, axis=0)
    img = np.expand_dims(img, axis=0)

    return Tensor(img, ms.float32)

def load_model(ckpt_path):

    network = LeNet5()

    param_dict = load_checkpoint(ckpt_path)

    load_param_into_net(
        network,
        param_dict
    )

    network.set_train(False)

    return network

def predict(
    image_path,
    ckpt_path
):

    network = load_model(ckpt_path)

    input_tensor = preprocess_image(image_path)

    output = network(input_tensor)

    logits = output.asnumpy()[0]

    probabilities = softmax(logits)

    pred = np.argmax(probabilities)

    result = {

        "predict": int(pred),

        "probabilities": {

            str(i): float(probabilities[i])

            for i in range(10)
        }
    }

    return result