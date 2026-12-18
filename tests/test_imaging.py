"""Synthetic positions, swapped confidence ranks and rendering geometry."""
from io import BytesIO

import numpy as np
from PIL import Image
import pytest
import SimpleITK as sitk

from mingjian.imaging import lesion_candidates
from mingjian.lesion_tracks import axial_tracks
from mingjian.viewer import Viewer


def make_volume():
    image = sitk.Image([100, 80, 9], sitk.sitkInt16)
    image.SetSpacing((0.8, 0.5, 1.5))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    image.SetOrigin((3, -8, 2))
    return image


def test_spatial_assignment_when_score_order_flips():
    image = make_volume()
    # The two boxes overlap but are closer to their own tracks. Input order
    # follows descending confidence, so the left-hand box changes rank.
    detections = np.array([
        [2, .41, .5, .20, .25, .85], [2, .51, .5, .20, .25, .45],
        [3, .50, .5, .20, .25, .82], [3, .42, .5, .20, .25, .48],
        [4, .41, .5, .20, .25, .72], [4, .51, .5, .20, .25, .38],
    ])
    tracks = axial_tracks(detections, image.GetSize(), image.GetSpacing())
    assert tracks == [[0, 3, 4], [1, 2, 5]]
    left, right = lesion_candidates(image, detections)
    assert [left["member_count"], right["member_count"]] == [3, 3]
    assert left["slice_index"] == 3 and left["score"] == .85
    assert left["box_size_mm"] == pytest.approx([16, 10])
    assert left["voxel_xyz"] == pytest.approx([41.5, 39.5, 3])
    assert left["world_xyz_mm"] == pytest.approx([-16.75, 25.2, 6.5])
    assert [row["slice_index"] for row in left["slice_boxes"]] == [2, 3, 4]
    assert left["slice_boxes"][0]["bbox_xyxy"] == pytest.approx([31, 30, 51, 50])


def test_missing_slice_respects_physical_spacing_and_gap_limit():
    image = make_volume()
    rows = [[plane, .4, .4, .12, .2, .5] for plane in [1, 3, 6]]
    assert [c["member_count"] for c in lesion_candidates(image, rows)] == [2, 1]
    image.SetSpacing((.8, .5, 6))
    assert len(lesion_candidates(image, rows)) == 3


def test_preserve_multiple_scoring_anchors_but_show_one_track():
    image = make_volume()
    rows = [[i, .5, .5, .1, .2, .6] for i in range(5)]
    candidate, = lesion_candidates(image, rows, anchors=rows[::4])
    assert candidate["slice_range"] == [0, 4]
    assert [m["voxel_xyz"][2] for m in candidate["presence_members"]] == [0, 4]
    assert lesion_candidates(image, []) == []
    with pytest.raises(ValueError, match="Slice index"):
        lesion_candidates(image, [[9, .5, .5, .12, .2, .8]])


def test_rendering_uses_physical_axes_and_slice_specific_box():
    image = make_volume()
    rows = [[1, .3, .5, .2, .2, .7], [2, .34, .5, .2, .2, .6]]
    candidate, = lesion_candidates(image, rows)
    viewer = Viewer()
    overlay = Image.open(BytesIO(viewer.slice_png(image, 2, candidates=[candidate])))
    assert overlay.size == (100, 80)
    assert overlay.getpixel((24, 32)) == (47, 224, 183)
    assert overlay.getpixel((20, 32)) != (47, 224, 183)
    montage = Image.open(BytesIO(viewer.montage(image, candidate)))
    assert montage.size == (1152, 424)
    with pytest.raises(ValueError, match="outside"):
        viewer.slice_png(image, 9)
