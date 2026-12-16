"""Synthetic perforated lug for the built-in study. Dimensions are in mm."""
import struct

import numpy as np


def demo_stl():
    # Extrude a flat mounting flange and a tapered web with a circular eye.
    x, y, z = np.indices((52, 16, 26)) + .5
    r2 = (x - 42)**2 + (z - 11)**2
    web = ((x <= 42) & (abs(z-11) < 11 - (x-4)/19)) | (r2 <= 9**2)
    solid = (x < 4) | ((abs(y-8) < 4) & web & (r2 > 4**2) &
                        ((x-15)**2 + (z-11)**2 > 5**2) &
                        ((x-29)**2 + (z-11)**2 > 4**2))
    solid = solid & ((x >= 4) | (z < 24))
    padded = np.pad(solid, 1)
    cells = np.argwhere(solid)
    facets = []
    for axis in range(3):
        a, b, c = np.roll(np.eye(3), -axis, axis=0)
        for side in (-1, 1):
            exposed = ~padded[tuple((cells + 1 + side*a.astype(int)).T)]
            corners = cells[exposed] + max(side, 0) * a
            for v, w in ((b, b+c), (b+c, c)):
                if side < 0:
                    v, w = w, v
                facets.append(np.stack((corners, corners+v, corners+w), axis=1))
    faces = np.concatenate(facets)
    records = np.zeros(len(faces), dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    records["vertices"] = faces
    records["normal"] = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    return bytes(80) + struct.pack("<I", len(faces)) + records.tobytes()
