import cv2
import numpy as np
from skimage import transform as trans

class FaceAligner:
    """
    Aligns facial landmarks to a standard coordinate system.
    Output: 112x112 Normalized Face Crop.
    """
    def __init__(self, output_size=(112, 112)):
        self.output_size = output_size
        # Standard reference points for ArcFace (112x112)
        self.src = np.array([
            [38.2946, 51.6963],  # left eye
            [73.5318, 51.6963],  # right eye
            [56.0252, 71.7366],  # nose
            [41.5493, 92.3655],  # left mouth
            [70.7299, 92.3655]   # right mouth
        ], dtype=np.float32)

    def align(self, img_numpy: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """
        img_numpy: RGB Image array (H, W, 3)
        landmarks: 5x2 array of coordination points
        """
        tform = trans.SimilarityTransform()
        tform.estimate(landmarks, self.src)
        M = tform.params[0:2, :]

        # Warp the image
        warped = cv2.warpAffine(
            img_numpy, 
            M, 
            self.output_size, 
            borderValue=0.0
        )
        return warped