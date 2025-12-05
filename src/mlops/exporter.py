import torch
import os
import shutil
from src.compute.modeling.backbone import IdentityEncoder

def export_model_for_triton(output_path: str = "deploy/triton_model_repo/identity_encoder/1/model.onnx"):
    """
    1. Load PyTorch Model.
    2. Export to ONNX (Optimized Graph).
    3. Save to Triton Repository structure.
    """
    print("🔄 Exporting PyTorch model to ONNX...")
    
    # Initialize Model
    device = 'cpu' # Exporting on CPU is fine
    model = IdentityEncoder(pretrained=True).to(device)
    model.eval()

    # Create Dummy Input (Batch: 1, RGB, 112x112)
    dummy_input = torch.randn(1, 3, 112, 112, device=device)

    # Export
    # Dynamic Axes allow batching: [Batch, 3, 112, 112]
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['embedding'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'embedding': {0: 'batch_size'}
        }
    )
    print(f"✅ Model saved to {output_path}")

def generate_triton_config(config_path: str = "deploy/triton_model_repo/identity_encoder/config.pbtxt"):
    """
    Writes the protobuf config for Triton.
    """
    config = """
name: "identity_encoder"
platform: "onnxruntime_onnx"
max_batch_size: 128
input [
  {
    name: "input"
    data_type: TYPE_FP32
    format: FORMAT_NCHW
    dims: [ 3, 112, 112 ]
  }
]
output [
  {
    name: "embedding"
    data_type: TYPE_FP32
    dims: [ 512 ]
  }
]
# Enterprise Optimization: Dynamic Batching
# Triton will wait up to 5ms to collect requests and form a batch of 32
dynamic_batching {
  preferred_batch_size: [ 16, 32 ]
  max_queue_delay_microseconds: 5000
}
instance_group [
  {
    count: 1
    kind: KIND_GPU
  }
]
"""
    with open(config_path, "w") as f:
        f.write(config)
    print(f"✅ Triton Config saved to {config_path}")

if __name__ == "__main__":
    # Ensure dirs exist
    os.makedirs("deploy/triton_model_repo/identity_encoder/1", exist_ok=True)
    export_model_for_triton()
    generate_triton_config()