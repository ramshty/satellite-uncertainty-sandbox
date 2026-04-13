import argparse
import json
import os
import pathlib
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import numpy as np
import torch

from solution import InferenceMode, SWAInferenceHandler
from util import calculate_calibration_curve, compute_cost, paint_reliability_diagram, seed_setup


ROOT = pathlib.Path(__file__).resolve().parent


def load_train_dataset(root: pathlib.Path) -> torch.utils.data.TensorDataset:
    train_xs = torch.from_numpy(np.load(root / "train_xs.npz")["train_xs"])
    train_meta = np.load(root / "train_ys.npz")
    train_ys = torch.from_numpy(train_meta["train_ys"])
    train_is_snow = torch.from_numpy(train_meta["train_is_snow"])
    train_is_cloud = torch.from_numpy(train_meta["train_is_cloud"])
    return torch.utils.data.TensorDataset(train_xs, train_is_snow, train_is_cloud, train_ys)


def load_validation_dataset(root: pathlib.Path) -> torch.utils.data.TensorDataset:
    val_xs = torch.from_numpy(np.load(root / "val_xs.npz")["val_xs"])
    val_meta = np.load(root / "val_ys.npz")
    val_ys = torch.from_numpy(val_meta["val_ys"])
    val_is_snow = torch.from_numpy(val_meta["val_is_snow"])
    val_is_cloud = torch.from_numpy(val_meta["val_is_cloud"])
    return torch.utils.data.TensorDataset(val_xs, val_is_snow, val_is_cloud, val_ys)


def load_test_xs(root: pathlib.Path) -> torch.Tensor:
    return torch.from_numpy(np.load(root / "test_xs.npz")["test_xs"])


def dataset_summary(root: pathlib.Path) -> Dict[str, object]:
    train_dataset = load_train_dataset(root)
    val_dataset = load_validation_dataset(root)
    test_xs = load_test_xs(root)

    train_xs, train_snow, train_cloud, train_ys = train_dataset.tensors
    val_xs, val_snow, val_cloud, val_ys = val_dataset.tensors

    def counts(values: torch.Tensor) -> Dict[str, int]:
        unique_values, unique_counts = torch.unique(values, return_counts=True)
        return {
            str(int(value.item())): int(count.item())
            for value, count in zip(unique_values, unique_counts)
        }

    return {
        "train": {
            "num_images": int(train_xs.size(0)),
            "image_shape": list(train_xs.shape[1:]),
            "label_counts": counts(train_ys),
            "snow_counts": counts(train_snow),
            "cloud_counts": counts(train_cloud),
        },
        "validation": {
            "num_images": int(val_xs.size(0)),
            "image_shape": list(val_xs.shape[1:]),
            "label_counts": counts(val_ys),
            "snow_counts": counts(val_snow),
            "cloud_counts": counts(val_cloud),
        },
        "test": {
            "num_images": int(test_xs.size(0)),
            "image_shape": list(test_xs.shape[1:]),
        },
    }


def save_dataset_preview(root: pathlib.Path, output_path: pathlib.Path) -> None:
    train_dataset = load_train_dataset(root)
    val_dataset = load_validation_dataset(root)
    train_xs, _, _, train_ys = train_dataset.tensors
    val_xs, _, _, val_ys = val_dataset.tensors

    fig, axes = plt.subplots(7, 6, figsize=(9, 10.5))
    for class_id in range(6):
        class_indices = torch.where(train_ys == class_id)[0][:6]
        for column, sample_index in enumerate(class_indices):
            axes[class_id, column].imshow(train_xs[sample_index].permute(1, 2, 0).numpy())
            axes[class_id, column].set_title(f"class {class_id}", fontsize=8)
            axes[class_id, column].set_axis_off()

    ambiguous_indices = torch.where(val_ys == -1)[0][:6]
    for column, sample_index in enumerate(ambiguous_indices):
        axes[6, column].imshow(val_xs[sample_index].permute(1, 2, 0).numpy())
        axes[6, column].set_title("ambiguous", fontsize=8)
        axes[6, column].set_axis_off()

    for column in range(len(ambiguous_indices), 6):
        axes[6, column].set_axis_off()

    fig.suptitle("Satellite patch samples by class id", fontsize=14)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def build_handler(
    root: pathlib.Path,
    mode: InferenceMode,
    swag_epochs: int,
    swag_lr: float,
    swag_update_interval: int,
    max_rank_deviation_matrix: int,
    bma_samples: int,
) -> Tuple[SWAInferenceHandler, torch.utils.data.TensorDataset, torch.utils.data.TensorDataset]:
    seed_setup()
    train_dataset = load_train_dataset(root)
    validation_dataset = load_validation_dataset(root)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0,
    )

    handler = SWAInferenceHandler(
        train_xs=train_dataset.tensors[0],
        model_dir=root,
        inference_mode=mode,
        swag_training_epochs=swag_epochs,
        swag_lr=swag_lr,
        swag_update_interval=swag_update_interval,
        max_rank_deviation_matrix=max_rank_deviation_matrix,
        num_bma_samples=bma_samples,
    )
    handler.train_model(train_loader)
    handler.run_calibration(validation_dataset)
    return handler, train_dataset, validation_dataset


def threshold_cost_curve(
    confidences: torch.Tensor,
    base_predictions: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    threshold_values = torch.cat(
        [
            torch.tensor([0.0], dtype=confidences.dtype),
            torch.unique(confidences, sorted=True),
        ]
    )
    curve = []
    best_entry = None
    for threshold in threshold_values.tolist():
        thresholded_predictions = torch.where(
            confidences <= threshold,
            -1 * torch.ones_like(base_predictions),
            base_predictions,
        )
        cost = compute_cost(thresholded_predictions, labels).item()
        entry = {"threshold": float(threshold), "cost": float(cost)}
        curve.append(entry)
        if best_entry is None or entry["cost"] < best_entry["cost"]:
            best_entry = entry

    assert best_entry is not None
    return best_entry, curve


def class_accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    metrics = {}
    for class_id in range(6):
        class_mask = labels == class_id
        metrics[str(class_id)] = float((predictions[class_mask] == labels[class_mask]).float().mean().item())
    return metrics


def save_confidence_extremes(
    images: torch.Tensor,
    labels: torch.Tensor,
    predictions: torch.Tensor,
    confidences: torch.Tensor,
    output_path: pathlib.Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_indices = torch.argsort(confidences)
    low_indices = sorted_indices[:5]
    high_indices = sorted_indices[-5:]
    selected_indices = torch.cat([low_indices, high_indices], dim=0)
    titles = ["least confident"] * 5 + ["most confident"] * 5

    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for axis, title, sample_index in zip(axes.flatten(), titles, selected_indices):
        axis.imshow(images[sample_index].permute(1, 2, 0).numpy())
        axis.set_title(
            f"{title}\npred={int(predictions[sample_index])} true={int(labels[sample_index])}\nconf={confidences[sample_index]:.3f}",
            fontsize=8,
        )
        axis.set_axis_off()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_threshold_cost_curve(
    threshold_curve: Sequence[Dict[str, float]],
    calibration_threshold: float,
    best_threshold: float,
    output_path: pathlib.Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds = [entry["threshold"] for entry in threshold_curve]
    costs = [entry["cost"] for entry in threshold_curve]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(thresholds, costs, color="#1f77b4", linewidth=2)
    ax.axvline(calibration_threshold, color="#d62728", linestyle="--", linewidth=1.5, label="used threshold")
    ax.axvline(best_threshold, color="#2ca02c", linestyle=":", linewidth=1.5, label="best threshold")
    ax.set_title("Abstention threshold vs validation cost")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Validation cost")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_class_accuracy_plot(class_metrics: Dict[str, float], output_path: pathlib.Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    class_ids = list(class_metrics.keys())
    accuracies = [class_metrics[class_id] for class_id in class_ids]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(class_ids, accuracies, color="#4c78a8")
    ax.set_ylim(0, 1)
    ax.set_title("Per-class validation accuracy")
    ax.set_xlabel("Class id")
    ax.set_ylabel("Accuracy")
    ax.grid(axis="y", alpha=0.25)
    for bar, accuracy in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(accuracy + 0.02, 0.98),
            f"{accuracy:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_mode_comparison_plot(reports: Sequence[Dict[str, object]], output_path: pathlib.Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode_names = [str(report["mode"]) for report in reports]
    metric_specs = [
        ("overall_accuracy", "Overall accuracy", "#4c78a8"),
        ("non_ambiguous_accuracy", "Known-class accuracy", "#59a14f"),
        ("ambiguous_unsure_rate", "Ambiguous abstention", "#f28e2b"),
        ("validation_cost", "Validation cost", "#e15759"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for axis, (metric_key, title, color) in zip(axes.flatten(), metric_specs):
        values = [float(report[metric_key]) for report in reports]
        bars = axis.bar(mode_names, values, color=color)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylim(0, 1.05 if metric_key != "validation_cost" else max(values) * 1.15)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.02 if metric_key != "validation_cost" else max(values) * 0.02),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("Validation comparison across inference modes", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def evaluate_model(
    root: pathlib.Path,
    mode: InferenceMode,
    swag_epochs: int,
    swag_lr: float,
    swag_update_interval: int,
    max_rank_deviation_matrix: int,
    bma_samples: int,
    output_dir: pathlib.Path,
) -> Dict[str, object]:
    handler, train_dataset, validation_dataset = build_handler(
        root=root,
        mode=mode,
        swag_epochs=swag_epochs,
        swag_lr=swag_lr,
        swag_update_interval=swag_update_interval,
        max_rank_deviation_matrix=max_rank_deviation_matrix,
        bma_samples=bma_samples,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    images, snow_labels, cloud_labels, labels = validation_dataset.tensors
    predicted_probabilities = handler.predict_probs(images)
    confidences, argmax_predictions = torch.max(predicted_probabilities, dim=-1)
    predicted_labels = handler.label_prediction(predicted_probabilities)

    non_ambiguous_mask = labels != -1
    ambiguous_mask = labels == -1
    unsure_mask = predicted_labels == -1

    best_threshold_entry, threshold_curve = threshold_cost_curve(confidences, argmax_predictions, labels)
    calibration_data = calculate_calibration_curve(
        predicted_probabilities.numpy(),
        labels.numpy().copy(),
        num_bins=20,
    )

    reliability_figure = paint_reliability_diagram(calibration_data)
    reliability_figure.savefig(output_dir / "reliability_diagram.png", dpi=160)
    plt.close(reliability_figure)

    save_confidence_extremes(
        images=images,
        labels=labels,
        predictions=predicted_labels,
        confidences=confidences,
        output_path=output_dir / "confidence_extremes.png",
    )

    report = {
        "project": "Satellite patch uncertainty sandbox",
        "mode": mode.name.lower(),
        "calibration_threshold": float(handler._calibration_threshold),
        "train_size": int(train_dataset.tensors[0].size(0)),
        "validation_size": int(images.size(0)),
        "overall_accuracy": float((predicted_labels == labels).float().mean().item()),
        "non_ambiguous_accuracy": float(
            (predicted_labels[non_ambiguous_mask] == labels[non_ambiguous_mask]).float().mean().item()
        ),
        "non_ambiguous_argmax_accuracy": float(
            (argmax_predictions[non_ambiguous_mask] == labels[non_ambiguous_mask]).float().mean().item()
        ),
        "ambiguous_unsure_rate": float((predicted_labels[ambiguous_mask] == -1).float().mean().item()),
        "prediction_unsure_rate": float(unsure_mask.float().mean().item()),
        "validation_cost": float(compute_cost(predicted_labels, labels).item()),
        "best_validation_cost": best_threshold_entry["cost"],
        "best_validation_threshold": best_threshold_entry["threshold"],
        "ece": float(calibration_data["ece"]),
        "class_accuracy": class_accuracy(predicted_labels[non_ambiguous_mask], labels[non_ambiguous_mask]),
        "snow_split_accuracy": {
            "clear": float(
                (predicted_labels[non_ambiguous_mask & (snow_labels == 0)] == labels[non_ambiguous_mask & (snow_labels == 0)])
                .float()
                .mean()
                .item()
            ),
            "snow": float(
                (predicted_labels[non_ambiguous_mask & (snow_labels == 1)] == labels[non_ambiguous_mask & (snow_labels == 1)])
                .float()
                .mean()
                .item()
            ),
        },
        "cloud_split_accuracy": {
            "clear": float(
                (predicted_labels[non_ambiguous_mask & (cloud_labels == 0)] == labels[non_ambiguous_mask & (cloud_labels == 0)])
                .float()
                .mean()
                .item()
            ),
            "cloud": float(
                (predicted_labels[non_ambiguous_mask & (cloud_labels == 1)] == labels[non_ambiguous_mask & (cloud_labels == 1)])
                .float()
                .mean()
                .item()
            ),
        },
        "threshold_cost_curve": threshold_curve,
    }

    save_threshold_cost_curve(
        threshold_curve=threshold_curve,
        calibration_threshold=float(handler._calibration_threshold),
        best_threshold=best_threshold_entry["threshold"],
        output_path=output_dir / "threshold_cost_curve.png",
    )
    save_class_accuracy_plot(
        class_metrics=report["class_accuracy"],
        output_path=output_dir / "class_accuracy.png",
    )

    with (output_dir / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report


def compact_report(report: Dict[str, object]) -> Dict[str, object]:
    return {
        "project": report["project"],
        "mode": report["mode"],
        "calibration_threshold": report["calibration_threshold"],
        "overall_accuracy": report["overall_accuracy"],
        "non_ambiguous_accuracy": report["non_ambiguous_accuracy"],
        "ambiguous_unsure_rate": report["ambiguous_unsure_rate"],
        "validation_cost": report["validation_cost"],
        "best_validation_cost": report["best_validation_cost"],
        "ece": report["ece"],
    }


def save_test_predictions(
    root: pathlib.Path,
    mode: InferenceMode,
    swag_epochs: int,
    swag_lr: float,
    swag_update_interval: int,
    max_rank_deviation_matrix: int,
    bma_samples: int,
    output_path: pathlib.Path,
) -> pathlib.Path:
    handler, _, _ = build_handler(
        root=root,
        mode=mode,
        swag_epochs=swag_epochs,
        swag_lr=swag_lr,
        swag_update_interval=swag_update_interval,
        max_rank_deviation_matrix=max_rank_deviation_matrix,
        bma_samples=bma_samples,
    )
    test_xs = load_test_xs(root)
    predicted_probabilities = handler.predict_probs(test_xs)
    predicted_labels = handler.label_prediction(predicted_probabilities)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        probabilities=predicted_probabilities.numpy(),
        labels=predicted_labels.numpy(),
        calibration_threshold=np.array([handler._calibration_threshold], dtype=np.float32),
    )
    return output_path


def compare_modes(
    root: pathlib.Path,
    modes: Sequence[str],
    swag_epochs: int,
    swag_lr: float,
    swag_update_interval: int,
    max_rank_deviation_matrix: int,
    bma_samples: int,
    output_dir: pathlib.Path,
) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for mode_name in modes:
        report = evaluate_model(
            root=root,
            mode=parse_mode(mode_name),
            swag_epochs=swag_epochs,
            swag_lr=swag_lr,
            swag_update_interval=swag_update_interval,
            max_rank_deviation_matrix=max_rank_deviation_matrix,
            bma_samples=bma_samples,
            output_dir=output_dir / mode_name.replace("-", "_"),
        )
        reports.append(compact_report(report))

    with (output_dir / "comparison_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(reports, handle, indent=2)

    save_mode_comparison_plot(reports, output_dir / "mode_comparison.png")
    return reports


def parse_mode(raw_mode: str) -> InferenceMode:
    mapping = {
        "map": InferenceMode.MAP,
        "swag-diagonal": InferenceMode.SWAG_DIAGONAL,
        "swag-full": InferenceMode.SWAG_FULL,
    }
    return mapping[raw_mode.lower()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible workflow for the satellite patch uncertainty project."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary_parser = subparsers.add_parser("summarize-data", help="Print a JSON summary of the dataset splits.")
    summary_parser.add_argument("--root", type=pathlib.Path, default=ROOT)

    preview_parser = subparsers.add_parser("preview-data", help="Export a class-by-class image grid.")
    preview_parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    preview_parser.add_argument("--output", type=pathlib.Path, default=ROOT / "outputs" / "dataset_preview.png")

    evaluate_parser = subparsers.add_parser("evaluate", help="Run the selected inference mode and export validation metrics.")
    evaluate_parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    evaluate_parser.add_argument("--mode", choices=["map", "swag-diagonal", "swag-full"], default="map")
    evaluate_parser.add_argument("--swag-epochs", type=int, default=30)
    evaluate_parser.add_argument("--swag-lr", type=float, default=0.045)
    evaluate_parser.add_argument("--swag-update-interval", type=int, default=1)
    evaluate_parser.add_argument("--max-rank-deviation-matrix", type=int, default=15)
    evaluate_parser.add_argument("--bma-samples", type=int, default=30)
    evaluate_parser.add_argument("--output-dir", type=pathlib.Path, default=ROOT / "outputs" / "evaluation")

    predict_parser = subparsers.add_parser("predict-test", help="Export probabilities and labels for the unlabeled test split.")
    predict_parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    predict_parser.add_argument("--mode", choices=["map", "swag-diagonal", "swag-full"], default="map")
    predict_parser.add_argument("--swag-epochs", type=int, default=30)
    predict_parser.add_argument("--swag-lr", type=float, default=0.045)
    predict_parser.add_argument("--swag-update-interval", type=int, default=1)
    predict_parser.add_argument("--max-rank-deviation-matrix", type=int, default=15)
    predict_parser.add_argument("--bma-samples", type=int, default=30)
    predict_parser.add_argument("--output", type=pathlib.Path, default=ROOT / "outputs" / "test_predictions.npz")

    compare_parser = subparsers.add_parser("compare-modes", help="Run multiple inference modes and export a comparison summary.")
    compare_parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    compare_parser.add_argument("--modes", nargs="+", choices=["map", "swag-diagonal", "swag-full"], default=["map", "swag-full"])
    compare_parser.add_argument("--swag-epochs", type=int, default=30)
    compare_parser.add_argument("--swag-lr", type=float, default=0.045)
    compare_parser.add_argument("--swag-update-interval", type=int, default=1)
    compare_parser.add_argument("--max-rank-deviation-matrix", type=int, default=15)
    compare_parser.add_argument("--bma-samples", type=int, default=30)
    compare_parser.add_argument("--output-dir", type=pathlib.Path, default=ROOT / "outputs" / "comparison")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "summarize-data":
        print(json.dumps(dataset_summary(args.root), indent=2))
        return

    if args.command == "preview-data":
        save_dataset_preview(args.root, args.output)
        print(args.output)
        return

    if args.command == "evaluate":
        report = evaluate_model(
            root=args.root,
            mode=parse_mode(args.mode),
            swag_epochs=args.swag_epochs,
            swag_lr=args.swag_lr,
            swag_update_interval=args.swag_update_interval,
            max_rank_deviation_matrix=args.max_rank_deviation_matrix,
            bma_samples=args.bma_samples,
            output_dir=args.output_dir,
        )
        print(json.dumps(compact_report(report), indent=2))
        return

    if args.command == "predict-test":
        output_path = save_test_predictions(
            root=args.root,
            mode=parse_mode(args.mode),
            swag_epochs=args.swag_epochs,
            swag_lr=args.swag_lr,
            swag_update_interval=args.swag_update_interval,
            max_rank_deviation_matrix=args.max_rank_deviation_matrix,
            bma_samples=args.bma_samples,
            output_path=args.output,
        )
        print(output_path)
        return

    if args.command == "compare-modes":
        reports = compare_modes(
            root=args.root,
            modes=args.modes,
            swag_epochs=args.swag_epochs,
            swag_lr=args.swag_lr,
            swag_update_interval=args.swag_update_interval,
            max_rank_deviation_matrix=args.max_rank_deviation_matrix,
            bma_samples=args.bma_samples,
            output_dir=args.output_dir,
        )
        print(json.dumps(reports, indent=2))
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
