"""No external image files: the test builds two temporary synthetic CT series."""
from uuid import uuid4

import numpy as np
import pytest
import SimpleITK as sitk

from mingjian.dicom_io import load_ct_image


def write_series(directory, label, offset):
    uid = f"2.25.{uuid4().int}"
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for index in range(3):
        pixels = np.full((12, 16), offset + index, dtype=np.int16)
        plane = sitk.GetImageFromArray(pixels)
        plane.SetSpacing((0.75, 0.5))
        plane.SetMetaData("0008|0060", "CT")
        plane.SetMetaData("0020|000e", uid)
        plane.SetMetaData("0020|0037", "0\\1\\0\\-1\\0\\0")
        plane.SetMetaData("0020|0032", f"5\\7\\{2 * index - 4}")
        # Deliberately reverse filename order relative to physical slice order.
        writer.SetFileName(str(directory / f"{label}-{2 - index}.dcm"))
        writer.Execute(plane)
    return uid


def test_dicom_selection_and_slice_geometry(tmp_path):
    uid = write_series(tmp_path, "first", -20)
    image = load_ct_image(tmp_path)
    assert image.GetSize() == (16, 12, 3)
    assert image.GetSpacing() == pytest.approx((0.75, 0.5, 2.0))
    assert image.TransformIndexToPhysicalPoint((2, 4, 1)) == pytest.approx((3.0, 8.5, -2.0))
    assert list(sitk.GetArrayFromImage(image)[:, 0, 0]) == [-20, -19, -18]
    second = write_series(tmp_path, "second", 7)
    with pytest.raises(ValueError, match="Multiple DICOM"):
        load_ct_image(tmp_path)
    assert load_ct_image(tmp_path, uid)[0, 0, 0] == -20
    assert load_ct_image(tmp_path, second)[0, 0, 0] == 7
    with pytest.raises(ValueError, match="not found"):
        load_ct_image(tmp_path, "unknown")


def test_empty_directory_and_mhd_round_trip(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ct_image(tmp_path)
    image = sitk.Image([11, 7, 5], sitk.sitkInt16)
    image.SetSpacing((1.5, 1.0, 2.0))
    path = tmp_path / "synthetic.mhd"
    sitk.WriteImage(image, str(path))
    assert load_ct_image(path).GetSpacing() == image.GetSpacing()
