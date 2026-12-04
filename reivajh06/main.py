from reivajh06.hyperparameters import *
from reivajh06.layer_types import *
from reivajh06.catssifier import Catssifier
from reivajh06.dataset import *
from reivajh06.layer_types import ConvType
from reivajh06.visualization.visualize import *
from reivajh06.model_evaluation import *
from reivajh06.model_saving import *

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("==== Preparing dataset ====")
    #train_loader, test_loader = prepare_breed_dataset()

    model = (
        Catssifier()

       .conv_block(
            ConvHyperparameters(ConvType.Conv_d2, 3, 16, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.Pool_d2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.Conv_d2, 16, 32, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.Pool_d2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.Conv_d2, 32, 64, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.Pool_d2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.Conv_d2, 64, 128, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.Pool_d2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.Conv_d2, 128, 256, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.Pool_d2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.Conv_d2, 256, 512, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.Pool_d2, 2, 2, 0)
        )
        .conv_block(
            ConvHyperparameters(ConvType.Conv_d2, 512, 1024, 3, 1, 1),
            ActivationFunction.ReLU,
            MaxPoolHyperparameters(PoolType.Pool_d2, 2, 2, 0)
        )
        .flatten()
        .dropout(0.5)
        .linear(1024 * 1 * 1, 32)
        .activation_function()
        .linear(32, 12)
    ).to(device)

    save_model_architecture(model)

    loaded_model = load_model("../resources/models/Catssifier Convolutional Network.json")
    print(loaded_model.architecture())

    visualize(model)
    #train(model, train_loader, epochs=50, learning_rate=0.001)
    #test(model, test_loader)
    save_model_parameters(model)
    train_and_plot(model, train_loader, test_loader, epochs=20)