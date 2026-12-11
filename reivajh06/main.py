from reivajh06.model.hyperparameters import *
from reivajh06.visualization.visualize import *
from reivajh06.model_saving import *
from reivajh06.dataset import *
from reivajh06.model_evaluation import *
from reivajh06.merged_datasets import prepare_merged_breed_dataset

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = prepare_breed_dataset()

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
        .flatten()
        .dropout(0.5)
        .linear(512 * 3 * 3, 32)
        .activation_function()
        .linear(32, 12)
    ).to(device)

    train(model, train_loader, epochs=20)
    test(model, test_loader)

    train_merged, test_merged = prepare_merged_breed_dataset()
    train(model, train_merged, epochs=20)
    test(model, test_merged)

"""    resnet = Catssifier.from_resnet("resnet18", 25, device=device)
    train(resnet, train_loader, epochs=10)
    test(resnet, test_loader)
    save_model(resnet)
    resnet_loaded = Catssifier.from_resnet("resnet18", 25, device=device)
    train(resnet_loaded, train_merged, epochs=10)
    test(resnet_loaded, test_merged)"""


