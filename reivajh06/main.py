from reivajh06.benchmark_run import run_benchmark
from reivajh06.model_saving import *
from reivajh06.dataset import *
from reivajh06.model_evaluation import test

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet_18_fine_tuned = load_model_architecture(
        "resnet18_fine_tuned.json",
        "../benchmarks/fsi_benchmark/merged_cats/resnet18_fine_tuned/",
        device
    )

    resnet_18_fine_tuned = load_model_parameters(
        resnet_18_fine_tuned,
        "resnet18_fine_tuned [EPOCH=20].pt",
        "../benchmarks/fsi_benchmark/merged_cats/resnet18_fine_tuned/epochs_20/",
                device
    )

    train_loader, test_loader = prepare_breed_dataset()
    test(resnet_18_fine_tuned, test_loader)

