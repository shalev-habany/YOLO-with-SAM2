from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Detection:
    box_xyxy: Tuple[float, float, float, float]
    label: str
    confidence: Optional[float] = None
    track_id: Optional[int] = None
    mask: Optional[np.ndarray] = None
