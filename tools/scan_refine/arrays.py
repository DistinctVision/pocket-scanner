"""NumPy layouts shared by feature matching, alignment and mesh fusion."""

import numpy as np
from numpy.typing import NDArray

DepthMap = NDArray[np.float32]  # H × W axial depth in metres
Poses = NDArray[np.float64]  # N × 4 × 4 camera-to-world transforms
Matches = NDArray[np.float64]  # M × 8 rows (i, j, XYZ in camera i, XYZ in camera j)
Indices = NDArray[np.intp]
