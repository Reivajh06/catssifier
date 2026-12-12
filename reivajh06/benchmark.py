import os
from copy import deepcopy
from datetime import timezone, datetime
from pathlib import Path
from typing import List

from torch.utils.data import Subset

from dataset import prepare_breed_dataset, prepare_species_dataset
from merged_datasets import prepare_merged_breed_dataset
from model_saving import save_model_architecture, save_model_parameters
from reivajh06.model.catssifier import Catssifier
from reivajh06.visualization.visualize import plot_loaders_samples, train_and_plot, plot_benchmark, plot_benchmark_winners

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

def _update_best_model(classification_type, run_model, accuracy, best_models):
    if best_models.get(classification_type)[1] < accuracy:
        best_models[classification_type] = (deepcopy(run_model), accuracy)

def _update_best_models(classification, run_model, accuracy, best_models):
    if "cat" in classification:
        _update_best_model("cat", run_model, accuracy, best_models)

    elif "dog" in classification:
        _update_best_model("dog", run_model, accuracy, best_models)

    elif "species" in classification:
        _update_best_model("species", run_model, accuracy, best_models)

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

    best_models = dict()
    best_models["cat"] = (None, 0)
    best_models["dog"] = (None, 0)
    best_models["species"] = (None, 0)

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
                run_model, accuracy = _epoch_run(
                    deepcopy(base_model),
                    classification,
                    dir_classification,
                    epochs,
                    results,
                    test_loader,
                    train_loader
                )

                _update_best_models(classification, run_model, accuracy, best_models)

    plot_benchmark(results, output_dir=benchmark_dir)
    plot_benchmark_winners(best_models, output_dir=benchmark_dir)

    print(f"[BENCHMARK] FINISHED BENCHMARK OF CLASSIFICATIONS {classifications} OF EPOCHS RUNS {epochs_run}")

    for classification, details in best_models.items():
        if details[0] is None:
            continue

        print(f"[BENCHMARK] BEST {classification} MODEL IS {details[0].get_name()} OF ACCURACY {details[1]}")

    return best_models

def _epoch_run(
        run_model,
        classification,
        dir_classification,
        epochs,
        results,
        test_loader,
        train_loader
):
    print(f"[BENCHMARK] EPOCHS RUN: {epochs}")

    run_dir = dir_classification / run_model.get_name() / f"epochs_{epochs}"
    report = train_and_plot(
        run_model,
        train_loader,
        test_loader,
        epochs=epochs,
        output_dir=run_dir,
        title_prefix=f"{classification} - {run_model.get_name()} ({epochs} epochs)",
        learning_rate=0.0001 if run_model.architecture().get("freeze") is False else 0.001
    )

    accuracy = report["test"]["accuracy"]

    print(f"[BENCHMARK] MODEL {run_model.get_name()} ACCURACY {accuracy}")

    results.append({
        "classification": classification,
        "name": run_model.get_name(),
        "epochs": epochs,
        "accuracy": report["test"]["accuracy"],
    })

    save_model_parameters(run_model, f"{run_model.get_name()} [EPOCH={epochs}]", run_dir)
    return run_model, accuracy