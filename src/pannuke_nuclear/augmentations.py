"""Paired geometry, mild H&E perturbation, and optional appearance changes.

This is an approximate fixed-stain perturbation, not Macenko/Vahadane
normalization or slide-specific stain estimation. No new dependencies.
"""

from copy import deepcopy

import numpy as np


class HistologyAugmentation:
    def __init__(self, config):
        self.config = deepcopy(config)
        geometry = config.get("geometry", {})
        stain = config.get("stain", {})
        appearance = config.get("appearance", {})
        self.geometry_enabled = geometry.get("enabled", True)
        self.rotate90 = geometry.get("rotate90", True)
        self.hflip_p = float(geometry.get("horizontal_flip_p", 0.5))
        self.vflip_p = float(geometry.get("vertical_flip_p", 0.5))
        self.stain_enabled = stain.get("enabled", True)
        self.stain_p = float(stain.get("p", 0.5))
        self.scale_range = np.asarray(stain.get("scale_range", [0.9, 1.1]), dtype=float)
        self.tissue_od_threshold = float(stain.get("tissue_od_threshold", 0.15))
        self.appearance_enabled = appearance.get("enabled", False)
        self.bc_p = float(appearance.get("brightness_contrast_p", 0.3))
        self.brightness_range = self.checked_range(appearance.get("brightness_range", [0.9, 1.1]), "brightness_range")
        self.contrast_range = self.checked_range(appearance.get("contrast_range", [0.9, 1.1]), "contrast_range")
        self.blur_p = float(appearance.get("blur_p", 0.1))
        self.noise_p = float(appearance.get("noise_p", 0.1))
        self.blur_sigma_range = self.checked_range(appearance.get("blur_sigma_range", [0.4, 0.8]), "blur_sigma_range")
        self.noise_std_range = self.checked_range(appearance.get("noise_std_range", [1.0, 3.0]), "noise_std_range")
        if self.blur_p + self.noise_p > 1:
            raise ValueError("blur_p + noise_p must not exceed 1 (mutually exclusive choices).")
        matrix = np.asarray(stain.get("matrix", [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]]), dtype=np.float32)
        for p in (self.hflip_p, self.vflip_p, self.stain_p, self.bc_p, self.blur_p, self.noise_p):
            if not np.isfinite(p) or not 0 <= p <= 1:
                raise ValueError("Augmentation probabilities must be between 0 and 1.")
        if (self.scale_range.shape != (2,) or not np.isfinite(self.scale_range).all()
                or not 0 < self.scale_range[0] <= self.scale_range[1]):
            raise ValueError("stain.scale_range must be positive [min, max].")
        if not np.isfinite(self.tissue_od_threshold) or self.tissue_od_threshold < 0:
            raise ValueError("tissue_od_threshold must be finite and nonnegative.")
        if (matrix.shape != (2, 3) or not np.isfinite(matrix).all()
                or np.any(matrix < 0) or np.linalg.matrix_rank(matrix) != 2):
            raise ValueError("stain.matrix must contain two independent nonnegative RGB OD vectors.")
        self.stain_matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        self.inverse_stain_matrix = np.linalg.pinv(self.stain_matrix).astype(np.float32)
        self.last_parameters = {}

    @staticmethod
    def checked_range(values, name):
        values = np.asarray(values, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or not 0 < values[0] <= values[1]:
            raise ValueError(f"{name} must be a positive [min, max] pair.")
        return values

    def __call__(self, image, mask, rng=None):
        # Dataset workers are seeded through seed_worker (NumPy RNG).
        rng = np.random if rng is None else rng
        self.last_parameters = {}
        image = np.array(image, dtype=np.float32, copy=True)
        mask = np.array(mask, copy=True)
        if image.ndim != 3 or image.shape[-1] != 3 or image.shape[:2] != mask.shape[:2]:
            raise ValueError("Expected aligned HWC RGB image and mask.")
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
            raise ValueError("Expected finite image values in [0, 255].")
        if self.geometry_enabled:
            if self.rotate90:
                if image.shape[0] != image.shape[1]:
                    raise ValueError("90-degree rotations require square training patches.")
                k = int(rng.choice(4))
                self.last_parameters["rotation_degrees"] = 90 * k
                image = np.rot90(image, k, axes=(0, 1))
                mask = np.rot90(mask, k, axes=(0, 1))
            if rng.random() < self.hflip_p:
                self.last_parameters["horizontal_flip"] = True
                image, mask = np.flip(image, 1), np.flip(mask, 1)
            if rng.random() < self.vflip_p:
                self.last_parameters["vertical_flip"] = True
                image, mask = np.flip(image, 0), np.flip(mask, 0)
        if self.stain_enabled and rng.random() < self.stain_p:
            image = self.perturb_he(image, rng)
        if self.appearance_enabled:
            image = self.perturb_appearance(image, rng)
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)

    def perturb_he(self, image, rng):
        """Scale H/E coefficients independently, retaining the OD residual."""
        flat = image.reshape(-1, 3)
        od = -np.log((flat + 1.0) / 256.0)
        # This tissue/background rule uses image intensity, never nucleus GT.
        tissue = np.linalg.norm(od, axis=1) > self.tissue_od_threshold
        if not tissue.any():
            return image.copy()
        tissue_od = od[tissue]
        concentrations = np.maximum(tissue_od @ self.inverse_stain_matrix, 0)
        scales = rng.uniform(*self.scale_range, size=2).astype(np.float32)
        self.last_parameters["he_scales"] = scales.tolist()
        # Preserve original OD not explained by the approximate fixed basis.
        # At scales [1, 1] this is exactly the original OD (up to rounding).
        augmented_od = tissue_od + (concentrations * (scales - 1)) @ self.stain_matrix
        augmented_od = np.maximum(augmented_od, 0)
        output = flat.copy()
        output[tissue] = np.clip(256.0 * np.exp(-augmented_od) - 1.0, 0, 255)
        return output.reshape(image.shape).astype(np.float32)

    @staticmethod
    def gaussian_blur(image, sigma):
        """Separable Gaussian filter with reflection padding; no channel mixing."""
        radius = max(1, int(np.ceil(3 * sigma)))
        coordinates = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-coordinates ** 2 / (2 * sigma ** 2))
        kernel /= kernel.sum()
        height, width = image.shape[:2]
        padded = np.pad(image, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
        vertical = np.zeros_like(image)
        for i, weight in enumerate(kernel):
            vertical += weight * padded[i:i + height]
        padded = np.pad(vertical, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
        result = np.zeros_like(image)
        for i, weight in enumerate(kernel):
            result += weight * padded[:, i:i + width]
        return result

    def perturb_appearance(self, image, rng):
        """Image-only changes, after geometry and stain perturbation."""
        if rng.random() < self.bc_p:
            brightness = float(rng.uniform(*self.brightness_range))
            contrast = float(rng.uniform(*self.contrast_range))
            # Shared scalar luminance pivot; no independently sampled RGB factors.
            mean_luminance = float((image @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).mean())
            image = (image - mean_luminance) * contrast + mean_luminance
            image = np.clip(image * brightness, 0, 255).astype(np.float32)
            self.last_parameters.update(brightness_factor=brightness, contrast_factor=contrast)
        choice = rng.random()
        if choice < self.blur_p:
            sigma = float(rng.uniform(*self.blur_sigma_range))
            image = self.gaussian_blur(image, sigma)
            self.last_parameters["blur_sigma"] = sigma
        elif choice < self.blur_p + self.noise_p:
            std = float(rng.uniform(*self.noise_std_range))
            image = image + rng.normal(0, std, image.shape).astype(np.float32)
            self.last_parameters["noise_std"] = std
        return np.clip(image, 0, 255).astype(np.float32)


def build_augmentation(config):
    """Old configs with augmentation='none' keep their original behavior."""
    if config is None or config == "none":
        return None
    if not isinstance(config, dict) or config.get("strategy") != "geometry_he":
        raise ValueError("augmentation must be 'none' or a geometry_he config object.")
    return HistologyAugmentation(config)