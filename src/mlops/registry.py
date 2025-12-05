import mlflow
import os
from src.config.settings import settings

def register_model_version(onnx_path: str, model_name: str = "identity_encoder"):
    """
    Uploads the ONNX model to MLflow and registers it.
    """
    mlflow.set_tracking_uri("http://localhost:5000") # Docker service URL in prod
    mlflow.set_experiment("tensortwin_prod")

    with mlflow.start_run():
        # Log Artifact
        mlflow.log_artifact(onnx_path, artifact_path="model")
        
        # Log Params
        mlflow.log_param("type", "onnx")
        mlflow.log_param("backbone", "resnet100")

        # Register
        run_id = mlflow.active_run().info.run_id
        model_uri = f"runs:/{run_id}/model"
        result = mlflow.register_model(model_uri, model_name)
        
        print(f"✅ Model registered: {model_name} (Version: {result.version})")

if __name__ == "__main__":
    # Example usage
    register_model_version("deploy/triton_model_repo/identity_encoder/1/model.onnx")