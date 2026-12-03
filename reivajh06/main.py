
from reivajh06.hyperparameters import *
from reivajh06.layer_types import *
from reivajh06.catssifier import Catssifier
from reivajh06.dataset import *
from reivajh06.layer_types import ConvType
from reivajh06.visualization.visualize import *

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("==== Preparing dataset ====")
    train_loader, test_loader = prepare_breed_dataset(training_size=256, test_size=256)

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
        .flatten()
        .dropout(0.5)
        .linear(64 * 16 * 16, 32)
        .activation_function()
        .linear(32, 37)
    )

    visualize(model)
    train_and_plot(model, train_loader, test_loader, epochs=40)
