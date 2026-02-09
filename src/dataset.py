"""
MSTAR dataset loading, preprocessing, and augmentation.

This module provides:
- Transform pipelines for training (with augmentation) and testing (deterministic)
- A custom Dataset class that wraps torchvision.datasets.ImageFolder for
  single-channel SAR image loading
- A factory function for creating DataLoaders from Hydra config
"""

import os

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class AddGaussianNoise:
    """
    Custom transform that adds zero-mean Gaussian noise to a tensor.

    This is a simple approximation of speckle variation. Real SAR speckle is
    multiplicative and follows a different distribution, but additive Gaussian
    noise is a standard augmentation baseline that helps regularize training.

    Args:
        std: Standard deviation of the Gaussian noise.
    """

    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std > 0:
            noise = torch.randn_like(tensor) * self.std
            return tensor + noise
        return tensor

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(std={self.std})"


class GrayscaleImageFolder(datasets.ImageFolder):
    """
    ImageFolder subclass that forces all images to single-channel grayscale.

    torchvision's default ImageFolder opens images in RGB mode, which triples
    memory usage and is incorrect for SAR data. This override ensures every
    image is loaded as a grayscale ('L' mode) PIL image.
    """

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        # Load directly as grayscale to avoid RGB conversion overhead
        img = Image.open(path).convert("L")
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target


def build_train_transforms(cfg: DictConfig) -> transforms.Compose:
    """
    Build the training transform pipeline with data augmentation.

    The pipeline:
    1. Resize to a consistent dimension (handles slight size variation in chips)
    2. Random augmentations (rotation, flips) — physically meaningful for SAR
    3. Convert to tensor (scales [0,255] -> [0.0, 1.0])
    4. Normalize with dataset mean/std
    5. Optional additive Gaussian noise

    Args:
        cfg: Full Hydra config (expects cfg.dataset sub-config).

    Returns:
        A composed transform pipeline.
    """
    transform_list: list = [
        transforms.Resize((cfg.dataset.image_size, cfg.dataset.image_size)),
    ]

    # --- Data augmentation (SAR-appropriate) ---
    aug = cfg.dataset.augmentation

    # Random rotation: vehicles appear at all azimuth angles in SAR imagery,
    # so rotation is a physically justified augmentation.
    if aug.random_rotation > 0:
        transform_list.append(
            transforms.RandomRotation(
                degrees=aug.random_rotation,
                fill=0,  # Fill border pixels with black (low backscatter)
            )
        )

    # Random flips: horizontal and vertical flips are valid because SAR
    # images don't have a fixed "up" direction (azimuth varies).
    if aug.horizontal_flip:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
    if aug.vertical_flip:
        transform_list.append(transforms.RandomVerticalFlip(p=0.5))

    # Convert PIL image to tensor (also scales to [0, 1])
    transform_list.append(transforms.ToTensor())

    # Normalize using training set statistics
    transform_list.append(
        transforms.Normalize(mean=cfg.dataset.mean, std=cfg.dataset.std)
    )

    # Optional additive Gaussian noise (applied after normalization)
    if aug.gaussian_noise_std > 0:
        transform_list.append(AddGaussianNoise(std=aug.gaussian_noise_std))

    return transforms.Compose(transform_list)


def build_test_transforms(cfg: DictConfig) -> transforms.Compose:
    """
    Build the test/validation transform pipeline (deterministic, no augmentation).

    Args:
        cfg: Full Hydra config (expects cfg.dataset sub-config).

    Returns:
        A composed transform pipeline.
    """
    return transforms.Compose(
        [
            transforms.Resize((cfg.dataset.image_size, cfg.dataset.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.dataset.mean, std=cfg.dataset.std),
        ]
    )


def build_dataloaders(cfg: DictConfig) -> tuple[DataLoader, DataLoader, list[str]]:
    """
    Create training and test DataLoaders from Hydra config.

    Args:
        cfg: Full Hydra config.

    Returns:
        Tuple of (train_loader, test_loader, class_names) where class_names
        is a list of the 10 target class names in alphabetical order
        (matching ImageFolder's default class-to-index mapping).
    """
    train_transforms = build_train_transforms(cfg)
    test_transforms = build_test_transforms(cfg)

    # Load datasets using our grayscale-aware ImageFolder
    train_dataset = GrayscaleImageFolder(
        root=cfg.dataset.train_dir,
        transform=train_transforms,
    )
    test_dataset = GrayscaleImageFolder(
        root=cfg.dataset.test_dir,
        transform=test_transforms,
    )

    # Extract class names (sorted alphabetically by ImageFolder convention)
    class_names = train_dataset.classes
    print(
        f"Found {len(train_dataset)} training images across {len(class_names)} classes"
    )
    print(f"Found {len(test_dataset)} test images")
    print(f"Classes: {class_names}")

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.dataset.batch_size,
        shuffle=True,  # Shuffle training data each epoch
        num_workers=cfg.dataset.num_workers,
        pin_memory=cfg.dataset.pin_memory,
        drop_last=True,  # Drop incomplete last batch for stable batch norm
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.dataset.batch_size,
        shuffle=False,  # Deterministic order for evaluation
        num_workers=cfg.dataset.num_workers,
        pin_memory=cfg.dataset.pin_memory,
        drop_last=False,  # Evaluate every sample
    )

    return train_loader, test_loader, class_names
