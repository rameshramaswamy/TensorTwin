import torch
import numpy as np
import cv2
import io
import threading
import time
from typing import List
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.compute.preprocessing.detector import FaceDetector
from src.compute.preprocessing.aligner import FaceAligner
from src.compute.modeling.backbone import IdentityEncoder
from src.core.schemas import EmbeddingResult
from src.utils.logger import setup_logger
from src.utils.exceptions import ModelError

logger = setup_logger("compute.pipeline")

class VisionPipeline:
    def __init__(self):
        logger.info("⚡ Initializing High-Performance Vision Pipeline...")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.use_amp = (self.device == 'cuda')  # Automatic Mixed Precision

        # Optimization: GPU Critical Section Lock
        # Prevents CUDA OOM by ensuring only one batch accesses the GPU at a time
        # while allowing multiple threads to do CPU preprocessing concurrently.
        self.gpu_lock = threading.Lock()

        try:
            # 1. Load Components
            self.detector = FaceDetector(device=self.device)
            self.aligner = FaceAligner()
            
            # 2. Load Model to Memory
            self.encoder = IdentityEncoder(pretrained=True).to(self.device)
            self.encoder.eval()

        except Exception as e:
            logger.critical(f"Model loading failed: {str(e)}")
            raise ModelError(f"Initialization Failed: {str(e)}")

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # 3. Optimization: Warm-up Routine
        self._warmup()

    def _warmup(self):
        """Runs a dummy inference to initialize CUDA buffers."""
        logger.info("🔥 Warming up GPU inference engine...")
        try:
            dummy_input = torch.randn(1, 3, 112, 112).to(self.device)
            with self.gpu_lock:
                with torch.no_grad():
                    if self.use_amp:
                        with torch.cuda.amp.autocast():
                            _ = self.encoder(dummy_input)
                    else:
                        _ = self.encoder(dummy_input)
            logger.info("✅ Pipeline Warm-up Complete.")
        except Exception as e:
            logger.warning(f"Warm-up failed (non-critical): {e}")

    def _load_image_from_bytes(self, data: bytes) -> Image.Image:
        """Helper to convert bytes to PIL Image"""
        return Image.open(io.BytesIO(data)).convert('RGB')

    def process_batch_memory(self, image_buffers: List[bytes]) -> List[EmbeddingResult]:
        """
        Optimization: Process images directly from RAM.
        Input: List of raw file bytes.
        Output: List of strict DTOs.
        """
        valid_results = []
        batch_tensors = []
        meta_data = [] # Stores context to map tensors back to metadata

        # ---------------------------------------------------------
        # Phase A: CPU Preprocessing (Parallelizable via ThreadPool outside)
        # ---------------------------------------------------------
        for idx, img_bytes in enumerate(image_buffers):
            try:
                img_pil = self._load_image_from_bytes(img_bytes)
                
                # Detect
                detections = self.detector.detect(img_pil)
                if not detections:
                    continue
                
                # Heuristic: Pick largest face / highest score
                best_face = max(detections, key=lambda x: x['score'])
                
                # Align (Affine Transform)
                aligned_face_np = self.aligner.align(np.array(img_pil), best_face['landmarks'])
                
                # Normalize & Tensorize
                # (H, W, C) -> (C, H, W)
                tensor = torch.from_numpy(aligned_face_np).permute(2, 0, 1).float()
                tensor = (tensor - 127.5) / 128.0 
                
                batch_tensors.append(tensor)
                
                # Encode Aligned Image to WebP (Lossless-ish, Small)
                # We do this here to avoid re-processing later for storage
                _, buf = cv2.imencode('.webp', cv2.cvtColor(aligned_face_np, cv2.COLOR_RGB2BGR))
                
                meta_data.append({
                    "bytes": buf.tobytes(),
                    "box": best_face['box'],
                    "score": best_face['score'],
                    "original_idx": idx # Useful if we need to map back to filenames
                })
                
            except (UnidentifiedImageError, Exception) as e:
                logger.error(f"Preprocessing failed for image index {idx}: {e}")

        if not batch_tensors:
            return []

        # ---------------------------------------------------------
        # Phase B: GPU Inference (Locked Critical Section)
        # ---------------------------------------------------------
        # Stack all images into one Batch Tensor: [Batch_Size, 3, 112, 112]
        input_batch = torch.stack(batch_tensors).to(self.device)
        
        with self.gpu_lock:
            with torch.no_grad():
                # FP16 Mixed Precision Context
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        embeddings = self.encoder(input_batch)
                else:
                    embeddings = self.encoder(input_batch)
                
                # Normalize (L2) - Crucial for Cosine Similarity
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                
                # Move to CPU immediately to free VRAM
                embeddings_np = embeddings.float().cpu().numpy()

        # ---------------------------------------------------------
        # Phase C: Result Packaging
        # ---------------------------------------------------------
        for i, data in enumerate(meta_data):
            valid_results.append(EmbeddingResult(
                original_path=f"memory_index_{data['original_idx']}", # Placeholder
                aligned_image_bytes=data['bytes'],
                embedding=embeddings_np[i].tolist(),
                detection_confidence=data['score'],
                bbox=data['box']
            ))

        return valid_results