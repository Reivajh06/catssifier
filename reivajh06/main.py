from reivajh06.hyperparameters import *
from reivajh06.layer_types import *
from reivajh06.catssifier import Catssifier
from reivajh06.dataset import *
from reivajh06.layer_types import ConvType
from reivajh06.visualization.visualize import *
from reivajh06.model_evaluation import *

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("==== Preparing dataset ====")
    train_loader, test_loader = prepare_species_dataset(training_size=256, test_size=256)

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
        .flatten()
        .linear(128 * 8 * 8, 32)
        .activation_function()
        .linear(32, 2)
    ).to(device)

    visualize(model)
    train(model, train_loader, epochs=10)
    test(model, test_loader)
    #train_and_plot(model, train_loader, test_loader, epochs=20)
