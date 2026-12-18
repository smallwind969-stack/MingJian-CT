"""Turn normalized per-slice detections into physical 3D review candidates.

The public interface begins after the detector: supply your own box array.
There is no embedded detector, inference service or trained threshold here.
"""
import numpy as np

from .lesion_tracks import axial_tracks, covered_by_anchor
from .viewer import Viewer


def _boxes(rows, depth):
    rows = np.asarray(rows, dtype=float)
    if not rows.size:
        return rows.reshape(0, 6)
    if rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all():
        raise ValueError("Expected finite (N, 6) detections")
    z = rows[:, 0]
    if np.any((z < 0) | (z >= depth) | (z != np.floor(z))):
        raise ValueError("Slice index outside the image or not integral")
    if np.any((rows[:, 1:] < 0) | (rows[:, 1:] > 1)) or (rows[:, 3:5] <= 0).any():
        raise ValueError("Expected normalized centres, positive sizes and scores in [0, 1]")
    return rows


def lesion_candidates(image, detections, *, anchors=None):
    """Aggregate boxes within one SimpleITK volume.

    Each row is (z, x_center, y_center, width, height, score). The slice is
    zero-based; the next four values are fractions of image width/height.

    Optionally pass externally selected detector rows as anchors. Without
    them each track uses its strongest observation for subsequent scoring.
    The display slice is the observation nearest the score-weighted mean z.
    """
    Viewer()._validate_image(image)
    depth = image.GetSize()[2]
    detections = _boxes(detections, depth)
    if not len(detections):
        return []
    original = _boxes([] if anchors is None else anchors, depth)
    if len(original) and not set(map(tuple, original)).issubset(set(map(tuple, detections))):
        raise ValueError("Detector anchors must be a subset of the input rows")
    old_seeds = {tuple(row[:6]) for row in original}
    tracks = axial_tracks(detections, image.GetSize(), image.GetSpacing())
    tracks.sort(key=lambda indices: -max(detections[index, 5] for index in indices))
    field_mm = np.asarray(image.GetSize()[:2]) * np.asarray(image.GetSpacing()[:2])
    retained, representatives, seed_rows, member_ranges = [], [], [], []
    for indices in tracks:
        rows = detections[indices]
        selected_rows = [row for row in rows if tuple(row) in old_seeds]
        if not selected_rows:
            # A short, already covered fragment is not an independent candidate.
            # Keep a distinct persistent trajectory or one split by an actual axial gap.
            if len(original) and len(rows) < 3 and all(
                    covered_by_anchor(row, original, field_mm, image.GetSpacing()[2]) for row in rows):
                continue
            selected_rows = [rows[np.argmax(rows[:, 5])]]
        centroid_z = np.average(rows[:, 0], weights=np.maximum(rows[:, 5], 1.e-8))
        representative = rows[np.argmin(abs(rows[:, 0] - centroid_z))].copy()
        representative[5] = rows[:, 5].max()
        representatives.append([*representative, len(rows)])
        start = len(seed_rows)
        seed_rows.extend([*row, 1] for row in selected_rows)
        member_ranges.append(slice(start, len(seed_rows)))
        retained.append(indices)
        if len(retained) == 150:
            break

    candidates = _format_candidates(image, np.asarray(representatives))
    seeds = _format_candidates(image, np.asarray(seed_rows))
    width, height, _ = image.GetSize()
    for item, indices, member_range in zip(candidates, retained, member_ranges):
        rows = detections[indices]
        item["slice_range"] = [int(rows[0, 0]), int(rows[-1, 0])]
        item["slice_boxes"] = [
            {"slice_index": int(z), "bbox_xyxy": [(x-w/2)*width, (y-h/2)*height,
                                                   (x+w/2)*width, (y+h/2)*height]}
            for z, x, y, w, h, _ in rows.tolist()]
        members = seeds[member_range]
        item["presence_members"] = [
            {key: seed[key] for key in ("score", "voxel_xyz", "world_xyz_mm", "box_size_mm")}
            for seed in members]
    return candidates


def _format_candidates(image, clusters):
    """Map box centres from edge-normalized coordinates to ITK centre indices."""
    width, height, _ = image.GetSize()
    result = []
    for i, row in enumerate(clusters, 1):
        z, xc, yc, w, h, confidence, count = map(float, row)
        voxel = [xc * width - .5, yc * height - .5, z]
        xyz = image.TransformContinuousIndexToPhysicalPoint(voxel)
        box = [(xc-w/2)*width, (yc-h/2)*height, (xc+w/2)*width, (yc+h/2)*height]
        result.append({'id': f'C{i:03d}', 'score': confidence, 'score_kind': 'detection_confidence',
                       'voxel_xyz': voxel, 'world_xyz_mm': list(xyz),
                       'bbox_xyxy': [round(float(v), 6) for v in box], 'slice_index': int(z),
                       'box_size_mm': [w*width*image.GetSpacing()[0], h*height*image.GetSpacing()[1]],
                       'member_count': int(count)})
    return result
