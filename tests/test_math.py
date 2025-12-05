import unittest
import numpy as np
from src.compute.preprocessing.aligner import FaceAligner

class TestPreprocessing(unittest.TestCase):
    def test_aligner_output_shape(self):
        aligner = FaceAligner()
        # Mock image: 500x500 RGB
        dummy_img = np.zeros((500, 500, 3), dtype=np.uint8)
        # Mock landmarks (random 5 points)
        dummy_lm = np.array([
            [100, 100], [200, 100], 
            [150, 150], 
            [120, 200], [180, 200]
        ], dtype=np.float32)
        
        result = aligner.align(dummy_img, dummy_lm)
        
        self.assertEqual(result.shape, (112, 112, 3))
        self.assertIsInstance(result, np.ndarray)

if __name__ == '__main__':
    unittest.main()