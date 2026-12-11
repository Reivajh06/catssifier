from reivajh06.model.hyperparameters import *
from reivajh06.visualization.visualize import *
from reivajh06.model_saving import *
from reivajh06.dataset import *
from reivajh06.model_evaluation import *
from reivajh06.merged_datasets import prepare_merged_dataset

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = prepare_breed_dataset()

    resnet = Catssifier.from_resnet("resnet34", 12, device=device)
    train(resnet, train_loader, epochs=10)
    test(resnet, test_loader)
    save_model(resnet)
    train_merged, test_merged = prepare_merged_dataset()
    resnet_loaded = Catssifier.from_resnet("resnet34", 12, device=device)
    train(resnet_loaded, train_merged, epochs=10)
    test(resnet_loaded, test_merged)

