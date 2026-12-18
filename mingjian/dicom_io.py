"""CT image loading with geometry-preserving DICOM series selection."""

from __future__ import annotations

from pathlib import Path

import SimpleITK as sitk


def load_ct_image(path: str | Path, series_id: str | None = None):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".mhd":
        return sitk.ReadImage(str(path))
    if not path.is_dir():
        raise FileNotFoundError("Expected a DICOM directory or MHD file")

    reader = sitk.ImageSeriesReader()
    series_ids = list(reader.GetGDCMSeriesIDs(str(path)) or [])
    if not series_ids:
        raise FileNotFoundError("No DICOM series found")
    if series_id is None:
        if len(series_ids) != 1:
            raise ValueError("Multiple DICOM series found; select one series explicitly")
        series_id = series_ids[0]
    elif series_id not in series_ids:
        raise ValueError("DICOM series not found")

    # GDCM sorts by Image Orientation/Position along the slice normal. Reversing
    # this list would change volume direction and invalidate voxel/world mapping.
    filenames = list(reader.GetGDCMSeriesFileNames(str(path), series_id))
    if not filenames:
        raise FileNotFoundError("DICOM series has no readable images")
    reader.SetFileNames(filenames)
    return reader.Execute()
