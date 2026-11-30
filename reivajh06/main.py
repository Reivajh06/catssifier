
from reivajh06.hyperparameters import *
from reivajh06.layer_types import *
from reivajh06.catssifier import Catssifier
from reivajh06.dataset import prepare_dataset
from reivajh06.layer_types import ConvType
from reivajh06.model_evaluation import train, test
from reivajh06.visualization.visualize import *

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("==== Preparing dataset ====")
    train_loader, test_loader = prepare_dataset(256, 256)

    model = (
        Catssifier()
        .conv_block(
            ConvHyperparameters(ConvType.D2, 3, 16, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.D2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.D2, 16, 32, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.D2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.D2, 32, 64, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.D2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.D2, 64, 128, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.D2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.D2, 128, 256, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.D2, 2, 2, 0)
        )
        .flatten()
        .linear(256 * 4 * 4, 128)
        .relu()
        .linear(128, 37)
    ).to(device)

    visualize(model)
    train(model, train_loader, epochs=20)
    test(model, test_loader)