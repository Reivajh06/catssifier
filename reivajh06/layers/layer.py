from collections import abc


class Layer(abc):

    def apply(self, x):
        raise NotImplemented