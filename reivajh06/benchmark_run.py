import torch

from benchmark import benchmark, BENCHMARK_FULL
from reivajh06.model.catssifier import Catssifier
from reivajh06.model.hyperparameters import ConvHyperparameters, MaxPoolHyperparameters
from reivajh06.model.layer_types import ActivationFunction, PoolType, ConvType

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_POOL_2X2 = MaxPoolHyperparameters(PoolType.Pool_d2, 2, 2, 0)

_RESNET_18_FROZEN = Catssifier.from_resnet("resnet18", name="resnet18_frozen", freeze=True, device=DEVICE)
_RESNET_18_FINE_TUNE = Catssifier.from_resnet("resnet18", name="resnet18_fine_tuned", freeze=False, device=DEVICE)
_RESNET_34_FROZEN = Catssifier.from_resnet("resnet34", name="resnet34_frozen", freeze=True, device=DEVICE)
_RESNET_34_FINE_TUNE = Catssifier.from_resnet("resnet34", name="resnet34_fine_tuned", freeze=False, device=DEVICE)

_SCRATCH_CONV_MAXPOOL = (
    Catssifier(name="scratch_conv_maxpool")
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 32, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 64, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 128, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 256, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 512, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .flatten()
    .linear(256)
    .activation_function(ActivationFunction.ReLU)
).to(DEVICE)

_SCRATCH_MULTI_CONV_MAXPOOL = (
    Catssifier(name="scratch_multi_conv_maxpool")
    .conv_hyperparameters(ConvHyperparameters(ConvType.Conv_d2, 32, 3, 1, 1))
    .activation_function(ActivationFunction.ReLU)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 32, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_hyperparameters(ConvHyperparameters(ConvType.Conv_d2, 64, 3, 1, 1))
    .activation_function(ActivationFunction.ReLU)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 64, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_hyperparameters(ConvHyperparameters(ConvType.Conv_d2, 128, 3, 1, 1))
    .activation_function(ActivationFunction.ReLU)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 128, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_hyperparameters(ConvHyperparameters(ConvType.Conv_d2, 256, 3, 1, 1))
    .activation_function(ActivationFunction.ReLU)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 256, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_hyperparameters(ConvHyperparameters(ConvType.Conv_d2, 512, 3, 1, 1))
    .activation_function(ActivationFunction.ReLU)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 512, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .flatten()
    .linear(256)
    .activation_function(ActivationFunction.ReLU)
).to(DEVICE)

_SCRATCH_CONV_MAXPOOL_DROPOUT = (
    Catssifier(name="scratch_conv_maxpool_dropout")
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 32, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 64, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 128, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 256, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .conv_block(ConvHyperparameters(ConvType.Conv_d2, 512, 3, 1, 1), ActivationFunction.ReLU, _POOL_2X2)
    .flatten()
    .dropout(0.5)
    .linear(256)
    .activation_function(ActivationFunction.ReLU)
).to(DEVICE)

_MODELS = [
    _SCRATCH_CONV_MAXPOOL,
    _SCRATCH_MULTI_CONV_MAXPOOL,
    _SCRATCH_CONV_MAXPOOL_DROPOUT,
    _RESNET_18_FROZEN,
    _RESNET_18_FINE_TUNE,
]

_EPOCHS_RUNS = [
    10,
    20
]

_CLASSIFICATIONS = ["cats", "merged_cats", "species"]


def run_benchmark():
    benchmark(
        _MODELS,
        _EPOCHS_RUNS,
        _CLASSIFICATIONS,
        name="fsi_benchmark"
    )
