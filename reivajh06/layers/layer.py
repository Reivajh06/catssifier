from abc import ABC

class Layer(ABC):

    def apply(self, x):
        raise NotImplemented