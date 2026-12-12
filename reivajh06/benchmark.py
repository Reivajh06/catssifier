import copy
import os
from datetime import timezone, datetime
from pathlib import Path
from typing import List
from copy import deepcopy

from torch.utils.data import Subset

from model_saving import save_model_architecture, save_model_parameters
from dataset import prepare_breed_dataset, prepare_species_dataset
from merged_datasets import prepare_merged_breed_dataset
from reivajh06.model.catssifier import Catssifier
from reivajh06.visualization.visualize import plot_loaders_samples, train_and_plot, plot_benchmark

BENCHMARK_FULL = ["species", "cats", "dogs", "merged_cats", "merged_dogs"]

def _classification_loaders(classification) -> tuple:
    if classification == "dogs":
        return prepare_breed_dataset(species="dog")

    if classification == "cats":
        return prepare_breed_dataset()

    if classification == "species":
        return prepare_species_dataset()

    if classification == "merged_cats":
        return prepare_merged_breed_dataset()

    if classification == "merged_dogs":
        return prepare_merged_breed_dataset(species="dog")

def _get_loader_classes(train_loader):
    dataset = train_loader.dataset

    while isinstance(dataset, Subset):
        dataset = dataset.dataset

    return dataset.classes

def benchmark(
        models:List[Catssifier],
        epochs_run:List[int],
        classifications:List[str],
        benchmark_parent="../benchmarks",
        name=None
):
    print("[BENCHMARK] PREPARING BENCHMARK")

    if name is None:
        name = f"{datetime.now(timezone.utc):%Y-%m-%d_%H-%M-%S}"

    best = None
    best_accuracy = 0
    results = []

    benchmark_dir = Path(benchmark_parent) / name

    for classification in classifications:
        print(f"[BENCHMARK] CLASSIFICATION: {str.upper(classification)}")

        dir_classification = Path(benchmark_dir) / classification
        os.makedirs(dir_classification, exist_ok=True)
        train_loader, test_loader = _classification_loaders(classification)
        plot_loaders_samples(train_loader, test_loader, output_dir=dir_classification, title_prefix=classification)

        class_names = _get_loader_classes(train_loader)

        for model in models:
            base_model = deepcopy(model).classes(class_names)
            print(f"[BENCHMARK] MODEL: {base_model.get_name()}")

            model_dir = Path(dir_classification) / base_model.get_name()
            save_model_architecture(base_model, parent_dir=model_dir)

            for epochs in epochs_run:
                run_model = deepcopy(base_model)
                print(f"[BENCHMARK] EPOCHS RUN: {epochs}")

                run_dir = dir_classification / run_model.get_name() / f"epochs_{epochs}"
                report = train_and_plot(
                    run_model,
                    train_loader,
                    test_loader,
                    epochs=epochs,
                    output_dir=run_dir,
                    title_prefix=f"{classification} - {run_model.get_name()} ({epochs} epochs)",
                )

                accuracy = report["test"]["accuracy"]

                print(f"[BENCHMARK] MODEL {run_model.get_name()} ACCURACY {accuracy}")

                results.append({
                    "classification": classification,
                    "name": run_model.get_name(),
                    "epochs": epochs,
                    "accuracy": report["test"]["accuracy"],
                })

                if best_accuracy < accuracy:
                    best = deepcopy(run_model)
                    best_accuracy = accuracy

                    if best is not None:
                        print(f"[BENCHMARK] MODEL {run_model.get_name()} HAS SURPASSED ")

                save_model_parameters(run_model, f"{run_model.get_name()} [EPOCH={epochs}]", run_dir)

    plot_benchmark(results, output_dir=benchmark_dir)

    print(f"[BENCHMARK] BEST MODEL {best.get_name()}")
    print(f"[BENCHMARK] BEST ACCURACY {best_accuracy}")
    print(f"[BENCHMARK] FINISHED BENCHMARK OF CLASSIFICATIONS {classifications} OF EPOCHS RUNS {epochs_run}")
    return best, best_accuracy