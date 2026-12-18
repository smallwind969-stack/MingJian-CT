from mingjian.demo import run_demo


def test_demo_retains_one_review_after_a_split():
    assert run_demo() == {
        "source_rows": [[0, 3, 4], [1, 2, 5]],
        "reversed": {"diameters_mm": [None, 5.0], "unmatched": 0},
        "split": {"diameters_mm": [None, None], "unmatched": 1},
    }
