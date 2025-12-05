import torch
import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image

class FaceDetector:
    """
    Wrapper for Face Detection.
    Currently uses MTCNN (Multi-task Cascaded Convolutional Networks).
    Future upgrade path: RetinaFace.
    """
    def __init__(self, device: str = None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        # keep_all=True returns all faces found. thresholds strictness.
        self.model = MTCNN(keep_all=True, device=self.device, thresholds=[0.6, 0.7, 0.7])

    def detect(self, image: Image.Image):
        """
        Input: PIL Image
        Output: list of dicts {'box': [x1, y1, x2, y2], 'landmarks': points}
        """
        # MTCNN returns boxes and landmarks
        boxes, probs, landmarks = self.model.detect(image, landmarks=True)

        results = []
        if boxes is not None:
            for i, box in enumerate(boxes):
                results.append({
                    "box": box.tolist(),         # [x1, y1, x2, y2]
                    "score": probs[i],
                    "landmarks": landmarks[i]    # 5 points [left_eye, right_eye, nose, left_mouth, right_mouth]
                })
        return results