from reivajh06.model.layer_types import ConvType, PoolType

class ConvHyperparameters:

    def __init__(self, type:ConvType, out_channels, kernel_size, stride, padding, in_channels=None):
        self.type = type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

class MaxPoolHyperparameters:

    def __init__(self, type:PoolType, kernel_size, stride, padding):
        self.type = type
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
