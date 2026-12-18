"""Follow two candidates through a score reversal and a second model run."""
import json

import numpy as np
import SimpleITK as sitk

from .doctor_review import assign_stable_ids, merge_ai_with_review, snapshot_findings
from .imaging import lesion_candidates
from .lesion_tracks import axial_tracks


def run_demo():
    image = sitk.Image([100, 80, 9], sitk.sitkInt16)
    image.SetSpacing((0.8, 0.5, 1.5))
    # z-index, normalized cx, cy, width, height, confidence. Within each
    # slice the higher-confidence row comes first, even after ranks flip.
    rows = np.array([
        [2, .41, .5, .20, .25, .85], [2, .51, .5, .20, .25, .45],
        [3, .50, .5, .20, .25, .82], [3, .42, .5, .20, .25, .48],
        [4, .41, .5, .20, .25, .72], [4, .51, .5, .20, .25, .38],
    ])
    tracks = axial_tracks(rows, image.GetSize(), image.GetSpacing())
    left, right = lesion_candidates(image, rows)
    first = snapshot_findings(assign_stable_ids([left, right]))[0]
    x, y, z = first["world_xyz_mm"]
    edited = dict(first, physician_edited=True, geometry_edited=True,
                  world_xyz_mm=[x, y + 1., z], diameter_mm=5.)

    def recheck(candidates):
        keyed = assign_stable_ids(candidates, [edited])
        snapshot = {"detection_revision": "next", "findings": snapshot_findings(keyed)}
        merged = merge_ai_with_review({"model_findings": [edited]}, snapshot)
        return {
            "diameters_mm": [r.get("diameter_mm") for r in merged["model_findings"]],
            "unmatched": len(merged["unmatched_physician_reviews"]),
        }

    # Reverse display order. Then simulate a split in which two candidates
    # share a previously reviewed anchor.
    split = dict(right, presence_members=[left])
    return {"source_rows": tracks, "reversed": recheck([right, left]),
            "split": recheck([split, left])}


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
