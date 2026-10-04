"""Create reproducible patch samplers using the Dataset's actual TP targets."""

import math

import torch
from torch.utils.data import WeightedRandomSampler
from tqdm import tqdm


class RecordedWeightedRandomSampler(WeightedRandomSampler):
    """Keep the epoch's sampled indices so training exposure can be logged."""

    def __iter__(self):
        self.last_indices = list(super().__iter__())

        return iter(self.last_indices)

    def epoch_summary(self, used_samples):
        # Exclude the final incomplete batch if DataLoader uses drop_last.
        indices = torch.tensor(self.last_indices[:used_samples], dtype=torch.long)
        selected = self.contains_class[indices]

        return {
            "sampled_patches": len(indices),
            "sampled_class_patches": int(selected.sum()),
            "sampled_class_patch_percent": float(selected.double().mean() * 100),
            "sampled_unique_patches": int(indices.unique().numel()),
            "sampled_unique_class_patches": int(indices[selected].unique().numel()),
        }


def build_class_oversampling_sampler(
    dataset,
    class_id=4,
    positive_weight=5.0,
    seed=42,
    num_samples=None,
):
    """Give patches containing a GT class a higher sampling probability.

    The dataset must return (image, targets), with targets['tp'] a 2D
    integer tensor. Use an unaugmented dataset to identify class presence.
    Draws use replacement and default to len(dataset) per epoch.
    """
    if len(dataset) == 0:
        raise ValueError("Dataset must not be empty.")
    
    if not isinstance(class_id, int) or class_id < 1:
        raise ValueError("class_id must be a positive integer.")
    
    if not math.isfinite(positive_weight) or positive_weight < 1:
        raise ValueError("positive_weight must be finite and at least 1.")
    
    if num_samples is None:
        num_samples = len(dataset)

    if not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError("num_samples must be a positive integer.")

    contains_class = torch.zeros(len(dataset), dtype=torch.bool)

    for index in tqdm(range(len(dataset)), desc="Inspect training TP targets", unit="patch"):
        _, targets = dataset[index]
        labels = torch.as_tensor(targets["tp"]).detach().cpu()

        if labels.ndim != 2 or labels.is_floating_point() or labels.is_complex():
            raise ValueError("Expected a 2D integer TP target.")
        
        contains_class[index] = (labels == class_id).any()

    positive_count = int(contains_class.sum())

    if positive_count == 0:
        raise ValueError(f"No training target contains class {class_id}.")

    weights = torch.ones(len(dataset), dtype=torch.double)
    weights[contains_class] = positive_weight
    generator = torch.Generator().manual_seed(seed)
    sampler = RecordedWeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=True,
        generator=generator,
    )
    sampler.contains_class = contains_class
    sampler.last_indices = []

    # Preview a draw using an independent generator, preserving training RNG.
    preview_indices = torch.multinomial(
        weights, num_samples, replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    expected_fraction = float(weights[contains_class].sum() / weights.sum())
    summary = {
        "class_id": class_id,
        "positive_weight": float(positive_weight),
        "dataset_patches": len(dataset),
        "patches_containing_class": positive_count,
        "draws_per_epoch": num_samples,
        "replacement": True,
        "seed": seed,
        "expected_class_patch_percent": 100 * expected_fraction,
        "preview_class_patch_draws": int(contains_class[preview_indices].sum()),
        "preview_unique_patches": int(preview_indices.unique().numel()),
        "preview_unique_class_patches": int(
            preview_indices[contains_class[preview_indices]].unique().numel()
        ),
    }
    
    return sampler, summary