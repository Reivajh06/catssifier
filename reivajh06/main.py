from reivajh06.model.catssifier import Catssifier
from reivajh06.model_evaluation import *
from reivajh06.benchmark import benchmark

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resnet18 = Catssifier.from_resnet("resnet18", 12)
    resnet34 = Catssifier.from_resnet("resnet34", 12)

    benchmark(
        models=[resnet18, resnet34],
        epochs_run=[10, 15],
        classifications=["cats"]
    )
