from abc import ABC, abstractmethod
class BaseDetector(ABC):
    @abstractmethod
    def __init__(self, inference_backend, landmarks=True):
        raise NotImplementedError("Subclass must implement __init__")

    @abstractmethod
    def prepare(self, nms_threshold: float = 0.4, **kwargs):
        raise NotImplementedError("Subclass must implement prepare()")

    @abstractmethod
    def detect(self, imgs, threshold: float = 0.5):
        raise NotImplementedError("Subclass must implement detect()")