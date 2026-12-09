from reivajh06.model.hyperparameters import *
from reivajh06.visualization.visualize import *
from reivajh06.model_saving import *
from reivajh06.dataset import *
from reivajh06.model_evaluation import *

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("==== Preparing dataset ====")
    train_loader, test_loader = prepare_species_dataset()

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

    visualize(model)
    resnet = Catssifier.from_resnet34(37, device)
    #train(resnet, train_loader, epochs=20, learning_rate=0.001)
    #test(resnet, test_loader)
    save_model_parameters(model)
    train_and_plot(resnet, train_loader, test_loader, epochs=10)