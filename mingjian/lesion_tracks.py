"""Link axial detector boxes in scan-aligned physical millimetres."""
import numpy as np
from scipy.optimize import linear_sum_assignment


VERSION = "physical-slice-tracks-v1"


def axial_tracks(rows, size_xyz, spacing_xyz):
    """Return row indices, allowing only one observation per lesion on each slice."""
    if not len(rows):
        return []
    field_mm = np.asarray(size_xyz[:2]) * np.asarray(spacing_xyz[:2])
    centres = rows[:, 1:3] * field_mm
    widths = rows[:, 3:5] * field_mm
    lower, upper = centres - widths / 2, centres + widths / 2
    areas = np.prod(widths, axis=1)
    z = rows[:, 0].astype(int)
    tracks = []
    active = []
    for plane in np.unique(z):
        new = np.flatnonzero(z == plane)
        # Break a trajectory after two missing observations, even on very thin CT.
        active = [track for track in active if plane - z[track[-1]] <= 2]
        matched = set()
        if active:
            end = np.array([track[-1] for track in active])
            overlap_sides = np.minimum(upper[end, None], upper[new]) - np.maximum(lower[end, None], lower[new])
            intersection = np.prod(np.maximum(overlap_sides, 0), axis=2)
            union = areas[end, None] + areas[new] - intersection
            iou = intersection / np.maximum(union, 1.e-9)
            distance = np.linalg.norm(centres[end, None] - centres[new], axis=2)
            diameter = np.minimum(np.sqrt(areas[end, None]), np.sqrt(areas[new]))
            dz = (plane - z[end, None]) * spacing_xyz[2]
            # Permit a small missing-slice gap only within the local lesion size.
            compatible = ((dz <= np.maximum(spacing_xyz[2], .75 * diameter))
                          & (iou >= .15) & (distance <= .75 * diameter))
            quality = iou + .25 * np.maximum(0., 1. - distance / np.maximum(diameter, 1.e-9))
            quality /= plane - z[end, None]
            track_indices, box_indices = linear_sum_assignment(np.where(compatible, -quality, 0.))
            for track_index, box_index in zip(track_indices, box_indices):
                if compatible[track_index, box_index]:
                    active[track_index].append(int(new[box_index]))
                    matched.add(int(new[box_index]))
        for index in new:
            if index not in matched:
                track = [int(index)]
                active.append(track)
                tracks.append(track)
    return tracks


def covered_by_anchor(row, seeds, field_mm, spacing_z):
    """A split singleton near an old scoring site must not create a second presentation."""
    sides = np.minimum(row[3:5], seeds[:, 3:5]) * field_mm
    local_diameter = np.sqrt(np.prod(sides, axis=1))
    axial_distance = abs(row[0] - seeds[:, 0]) * spacing_z
    overlap = (row[3:5] + seeds[:, 3:5]) / 2 - abs(row[1:3] - seeds[:, 1:3])
    return bool(np.any((axial_distance <= np.maximum(spacing_z, .75 * local_diameter))
                       & (overlap > 0).all(axis=1)))
