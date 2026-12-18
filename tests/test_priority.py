"""Demonstrate the distinction between continuous context and review policy."""
import numpy as np
import pytest

from mingjian.review_priority import (
    VERSION, continuity_features, reorder_pending, sample_patch, score_lesion,
)


def test_opposed_rays_detect_two_sided_continuity_and_ignore_axis_order():
    # Two bright columns through the centre vs the same columns on only one side.
    tubes = np.zeros((1, 2, 20, 20, 20), dtype=np.uint8)
    tubes[:, :, :, 9:11, 9:11] = 255
    half = tubes.copy()
    half[:, :, :10, :, :] = 0
    features = continuity_features(tubes, [.5])
    assert features.shape == (1, 29)
    assert features[0, 1] > continuity_features(half, [.5])[0, 1]
    assert np.allclose(features, continuity_features(tubes.swapaxes(2, 4), [.5]))


def test_patch_shape_bounds_and_synthetic_logistic_projection():
    volume = np.full((48, 48, 48), -1000., dtype=np.float32)
    volume[18:30, 18:30, 18:30] = 400
    patch = sample_patch(volume, (23.5, 23.5, 23.5), (1, 1, 1))
    assert patch.dtype == np.uint8 and patch.shape == (2, 20, 20, 20)
    assert patch[0].sum() > patch[1].sum()
    # A generated identity projection on the input logit only, no trained weights.
    projection = {"mean": np.zeros(29), "scale": np.ones(29),
                  "coef": np.eye(1, 29)[0], "intercept": 0.0}
    assert score_lesion([patch, patch], [.2, .8], projection) == pytest.approx(.8)
    with pytest.raises(ValueError):
        score_lesion([patch], [.2, .8], projection)


def queued(name, score, tier="review", protected=False):
    return {"id": name, "screen_tier": tier,
            "lesion_presence": {"review_priority_version": VERSION,
                                "review_priority_score": score,
                                "physician_protected": protected}}


def test_reordering_never_removes_a_row_or_moves_a_protected_position():
    items = [queued("A", .1), queued("B", .9, "main"), queued("C", .7, protected=True),
             queued("D", .8), queued("E", .8)]
    assert [c["id"] for c in reorder_pending(items)] == ["D", "B", "C", "E", "A"]
    assert [c["id"] for c in items] == list("ABCDE")


@pytest.mark.parametrize("invalid", [None, float("nan"), True, -0.01, 1.01])
def test_partial_or_invalid_scores_preserve_the_entire_order(invalid):
    items = [queued("A", .1), queued("B", invalid), queued("C", .9)]
    assert reorder_pending(items) == items
    items[1] = queued("B", .6)
    items[1]["lesion_presence"]["review_priority_version"] = "other"
    assert reorder_pending(items) == items
