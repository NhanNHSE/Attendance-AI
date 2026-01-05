from abc import ABC, abstractmethod

class BaseArcFace(ABC):
    @abstractmethod
    def __init__(self, rec_name='./models/onnx/arcface_r100_v1/arcface_r100_v1.onnx',
                 input_mean: float = 0.,
                 input_std: float = 1.,
                 swapRB=True,
                 **kwargs
                 ):
        raise NotImplementedError("Subclass must implement __init__")
    
    @abstractmethod
    def prepare(self, **kwargs):
        raise NotImplementedError("Subclass must implement prepare")
    
    @abstractmethod
    def get_embedding(self, face_image):
        raise NotImplementedError("Subclass must implement get_embedding")
    
class BaseFaceGenderAge(ABC):
    @abstractmethod
    def __init__(self, rec_name='./models/onnx/genderage_v1/genderage_v1.onnx', outputs=None, **kwargs):
        raise NotImplementedError("Subclass must implement __init__")

    # warmup
    @abstractmethod
    def prepare(self, **kwargs):
        raise NotImplementedError("Subclass must implement prepare")

    @abstractmethod
    def get(self, face_img):
        raise NotImplementedError("Subclass must implement get")
    

class BaseMaskDetection: # Lưu ý: Lớp này không kế thừa từ ABC, nó chỉ có các phương thức trừu tượng
    @abstractmethod
    def __init__(self, rec_name='./models/onnx/genderage_v1/genderage_v1.onnx', outputs=None, **kwargs):
        raise NotImplementedError("Subclass must implement __init__")

    # warmup
    @abstractmethod
    def prepare(self, **kwargs):
        raise NotImplementedError("Subclass must implement prepare")

    @abstractmethod
    def get(self, face_img):
        raise NotImplementedError("Subclass must implement get")
    
class BaseDetectorInfer:
    @abstractmethod
    def __init__(self, model='./models/onnx/centerface/centerface.onnx',
                 output_order=None, **kwargs):
        self.rec_model = None
        self.model_name = None
        self.stream = None
        self.input_ptr = None
        self.input_shape = None
        self.output_order = output_order

    @abstractmethod
    def prepare(self, **kwargs):
        raise NotImplementedError("Subclass must implement prepare")

    @abstractmethod
    def run(self, input):
        raise NotImplementedError("Subclass must implement run")