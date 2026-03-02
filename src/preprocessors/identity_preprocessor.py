from __future__ import annotations

import numpy as np

from preprocessors.base_preprocessor import BasePreprocessor


class IdentityPreprocessor(BasePreprocessor):
    def process(self, frame: np.ndarray) -> np.ndarray:
        return frame
