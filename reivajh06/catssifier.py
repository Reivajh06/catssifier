from torch import nn
from torch import optim

class Catssifier(nn.Module):

    def __init__(self):
        self.criterion = nn.CrossEntropyLoss
        self.optimizer = optim.Adagrad
