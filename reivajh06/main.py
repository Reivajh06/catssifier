from PIL import Image

from reivajh06.dataset import TEST_TRANSFORM, prepare_breed_dataset
from reivajh06.merged_datasets import prepare_merged_breed_dataset
from reivajh06.model.catssifier import Catssifier
from reivajh06.model_evaluation import *
from reivajh06.model_saving import save_model_parameters, load_model_parameters

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

