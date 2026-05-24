import numpy as np

def softmax(x):

    exp_x = np.exp(x - np.max(x))

    return exp_x / exp_x.sum()