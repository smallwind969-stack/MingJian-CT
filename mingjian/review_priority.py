"""Opposed-ray features for ordering the pending review queue.

All inputs are supplied by the caller. No detector, trained coefficients or
clinical cutoffs are distributed. Ordering never removes an observation.
"""
from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import expit, logit


VERSION = "r80-opposed-ray-review-v1"
_GRID = np.indices((20, 20, 20), dtype=float) - 9.5

# The 26 directed neighbours form 13 opposite pairs on four concentric radii.
_axes = np.array([d for d in product((-1, 0, 1), repeat=3)
                  if any(d) and next(v for v in d if v) == 1], dtype=float)
_axes /= np.linalg.norm(_axes, axis=1, keepdims=True)
_offsets = _axes[:, None, :] * np.array([2., 4., 6., 8.])[None, :, None]
_grid = (9.5 + np.array([1., -1.])[:, None, None, None] * _offsets).transpose(3, 0, 1, 2)


def sample_patch(volume, voxel_xyz, spacing_xyz):
    """Match the uint8 training blocks at 0.8 and 1.6 mm per sample."""
    if np.ndim(volume) != 3:
        raise ValueError("Expected a ZYX volume")
    if np.shape(voxel_xyz) != (3,) or np.shape(spacing_xyz) != (3,):
        raise ValueError("Expected XYZ coordinates and spacing")
    if not np.isfinite([voxel_xyz, spacing_xyz]).all() or (np.asarray(spacing_xyz) <= 0).any():
        raise ValueError("Expected a finite centre and finite positive spacing")
    center = np.asarray(voxel_xyz, dtype=float)[::-1, None, None, None]
    spacing = np.asarray(spacing_xyz, dtype=float)[::-1, None, None, None]
    patches = []
    for step in (.8, 1.6):
        samples = map_coordinates(volume, center + _GRID * step / spacing,
                                  order=1, mode="constant", cval=-1000.)
        patches.append(np.rint((np.clip(samples, -1000., 400.) + 1000.) * (255. / 1400.)).astype(np.uint8))
    return np.stack(patches)


def continuity_features(patches, parent_scores):
    """One 29-component row per anchor: input logit + 14 features per scale.

    Each scale contributes 6 continuity summaries (max and 80th percentile
    over 13 axes, for 3 radial ranges), 4 opposed-pair maxima and 4 medians.
    Parent scores come from an upstream estimator, not the ordering model.
    """
    patches = np.asarray(patches)
    scores = np.asarray(parent_scores, dtype=float)
    if (scores.ndim != 1 or len(scores) == 0 or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))
            or patches.shape != (len(scores), 2, 20, 20, 20) or patches.dtype != np.uint8):
        raise ValueError("invalid review ranking input")
    rows = []
    for patch, score in zip(patches, scores):
        row = [logit(np.clip(score, 1.e-5, 1.-1.e-5))]
        for block in patch:
            rays = map_coordinates(block, _grid, output=np.float32, order=1, prefilter=False)
            medians = np.median(rays, axis=(0, 1))
            paired = rays.min(axis=0) - medians
            continuity = np.stack([paired[:, first:].min(axis=1) for first in (0, 1, 2)])
            strongest = continuity.max(axis=1)
            upper_percentile = np.percentile(continuity, 80, axis=1)
            row.extend(np.column_stack((strongest, upper_percentile)).ravel())
            row.extend(paired.max(axis=0))
            row.extend(medians)
        rows.append(row)
    return np.asarray(rows)


def score_lesion(patches, parent_scores, model):
    """Apply caller-provided coefficients, pooling scores over anchors by max."""
    rows = continuity_features(patches, parent_scores)
    vectors = {}
    for key in ("mean", "scale", "coef"):
        value = np.asarray(model[key], dtype=float)
        if value.shape != (rows.shape[1],) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key} vector")
        vectors[key] = value
    intercept = float(model["intercept"])
    if (vectors["scale"] <= 0).any() or not np.isfinite(intercept):
        raise ValueError("Invalid normalization or intercept")
    standardized = (rows - vectors["mean"]) / vectors["scale"]
    return float(expit(standardized @ vectors["coef"] + intercept).max())


def reorder_pending(candidates):
    """Return a new list. Non-review and physician-protected positions stay fixed.

    Each eligible row supplies lesion_presence.review_priority_score and
    lesion_presence.review_priority_version. If any score is missing,
    invalid or from another version, preserve the whole input order.
    """
    retained = list(candidates)
    positions = [index for index, item in enumerate(retained)
                 if item.get('screen_tier') == 'review'
                 and not (item.get('lesion_presence') or {}).get('physician_protected')]
    queue = [retained[i] for i in positions]
    priorities = [(item.get('lesion_presence') or {}).get('review_priority_score') for item in queue]
    if len(queue) > 1 and all(
            (item.get('lesion_presence') or {}).get('review_priority_version') == VERSION
            and type(value) in (float, int) and 0 <= value <= 1 for item, value in zip(queue, priorities)):
        ordered = sorted(queue, key=lambda item: item['lesion_presence']['review_priority_score'], reverse=True)
        for index, item in zip(positions, ordered):
            retained[index] = item
    return retained
