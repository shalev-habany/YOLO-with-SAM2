from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BasePreprocessor(ABC):
    @abstractmethod
    def process(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError
