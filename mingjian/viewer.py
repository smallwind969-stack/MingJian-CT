"""Render axial boxes and physical LPS views in memory.

These routines do not anonymize pixels. Use generated volumes for public demos.
"""
import io
import itertools
import math
from threading import RLock

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw


class Viewer:
    """Rendering-only subset of the workstation, without inference or file storage."""

    def __init__(self, max_volume_bytes=512 * 1024**2):
        self.lock = RLock()
        self.max_volume_bytes = max_volume_bytes

    def _budget(self, size, bytes_per_voxel=8):
        if len(size) != 3 or any(int(n) <= 0 for n in size):
            raise ValueError('Expected a non-empty 3D scalar CT')
        total = math.prod(map(int, size)) * int(bytes_per_voxel)
        if total > self.max_volume_bytes:
            raise ValueError('CT exceeds decoded volume budget')
        return total

    def _validate_image(self, image):
        if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError('Expected a 3D scalar CT')
        self._budget(image.GetSize(), image.GetSizeOfPixelComponent())
        direction = np.asarray(image.GetDirection()).reshape(3, 3)
        if (not np.all(np.isfinite(image.GetOrigin())) or not np.all(np.isfinite(image.GetSpacing()))
                or any(s <= 0 for s in image.GetSpacing())
                or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4)):
            raise ValueError('Invalid CT physical geometry')

    @staticmethod
    def metadata(image):
        return {'size_xyz': list(image.GetSize()), 'spacing_xyz': list(image.GetSpacing()),
                'origin_xyz': list(image.GetOrigin()), 'direction': list(image.GetDirection()),
                'slice_count': image.GetSize()[2], 'coordinate_system': 'ITK physical LPS (mm)',
                'pixel_type': image.GetPixelIDTypeAsString(), 'intensity': 'Original CT HU; MHD assumed HU',
                'privacy': 'No patient tags rendered; burned-in pixel identifiers may remain'}

    @staticmethod
    def _window(pixels, center, width):
        center, width = float(center), float(width)
        if not math.isfinite(center) or not math.isfinite(width) or width <= 0:
            raise ValueError('Window center must be finite and width positive')
        return (np.clip((np.asarray(pixels, np.float32) - (center-width/2))/width, 0, 1)*255).astype(np.uint8)

    @staticmethod
    def _png(image):
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        return buffer.getvalue()

    def slice_png(self, image, z, window_center=-600, window_width=1500, candidates=None):
        with self.lock:
            z = int(z)
            if not 0 <= z < image.GetSize()[2]:
                raise ValueError('Slice index outside CT')
            pixels = sitk.GetArrayViewFromImage(image)[z]
            output = Image.fromarray(self._window(pixels, window_center, window_width)).convert('RGB')
            draw = ImageDraw.Draw(output)
            for candidate in candidates or []:
                box = next((entry['bbox_xyxy'] for entry in candidate.get('slice_boxes', [])
                            if entry['slice_index'] == z), None)
                if box is None and int(candidate['slice_index']) == z:
                    box = candidate['bbox_xyxy']
                if box is not None:
                    draw.rectangle(box, outline=(47, 224, 183), width=2)
            return self._png(output)

    def montage(self, image, candidate, window_center=-600, window_width=1500, crop_fraction=.8):
        """True physical LPS axial/coronal/sagittal MPR, even for oblique scans.

        Each output uses equal physical spacing in its two display axes.
        Candidate-centred crop reduces visible borders; pixels are not certified
        anonymous. Only fixed labels and crosshairs are added to the source CT.
        """
        with self.lock:
            self._validate_image(image)
            if not 0 < float(crop_fraction) <= 1:
                raise ValueError('crop_fraction must be in (0,1]')
            center = np.asarray(candidate['world_xyz_mm'], float)
            if center.shape != (3,) or not np.all(np.isfinite(center)):
                raise ValueError('Invalid physical candidate coordinate')
            corners = np.asarray([image.TransformContinuousIndexToPhysicalPoint(tuple(map(float, corner)))
                                  for corner in itertools.product(*[(-.5, n-.5) for n in image.GetSize()])])
            extent = corners.max(axis=0)-corners.min(axis=0)
            output = Image.new('RGB', (1152, 424), (8, 15, 24))
            # z is upward on coronal/sagittal panels. Physical basis describes
            # the actual resampling grid, not just a resized index-space slice.
            planes = [('AXIAL / LPS', [1,0,0], [0,1,0], 0,1),
                      ('CORONAL / LPS', [1,0,0], [0,0,-1], 0,2),
                      ('SAGITTAL / LPS', [0,1,0], [0,0,-1], 1,2)]
            draw = ImageDraw.Draw(output)
            for panel, (label, horizontal, vertical, a, b) in enumerate(planes):
                u, v = np.asarray(horizontal, float), np.asarray(vertical, float)
                width_mm, height_mm = extent[a]*crop_fraction, extent[b]*crop_fraction
                pitch = max(width_mm, height_mm)/384
                size = [max(1, min(384, round(width_mm/pitch))), max(1, min(384, round(height_mm/pitch))), 1]
                origin = center - u*(size[0]-1)*pitch/2 - v*(size[1]-1)*pitch/2
                direction = np.column_stack([u, v, np.cross(u,v)])
                resampled = sitk.Resample(image, size, sitk.Transform(), sitk.sitkLinear,
                                         origin.tolist(), [pitch,pitch,1.], direction.ravel().tolist(),
                                         -1000., sitk.sitkFloat32)
                pixels = sitk.GetArrayViewFromImage(resampled)[0]
                plane = Image.fromarray(self._window(pixels, window_center, window_width)).convert('RGB')
                x, y = panel*384+(384-size[0])//2, 24+(384-size[1])//2
                output.paste(plane, (x,y))
                cx, cy = x+size[0]//2, y+size[1]//2
                draw.line((cx-9,cy,cx+9,cy), fill=(47,224,183), width=1)
                draw.line((cx,cy-9,cx,cy+9), fill=(47,224,183), width=1)
                draw.text((panel*384+10, 7), label, fill=(220,232,241))
            draw.text((10, 409), 'RESEARCH CANDIDATE | Original CT pixels | Burned-in identifiers may remain', fill=(167,182,196))
            return self._png(output)
