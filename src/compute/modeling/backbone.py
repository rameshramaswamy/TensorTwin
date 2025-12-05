import torch
import torch.nn as nn
import timm

class IdentityEncoder(nn.Module):
    """
    The Core Neural Network.
    Backbone: ResNet50 (modifiable to ResNet100-IR).
    Output: 512-dim normalized embedding.
    """
    def __init__(self, model_name='resnet50', embedding_dim=512, pretrained=True):
        super(IdentityEncoder, self).__init__()
        
        # Load backbone from timm, remove classification head (num_classes=0)
        # generic_backbone is used for prototype validation.
        # For production: Replace with specific ArcFace implementation.
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=0, 
            global_pool=''  # We handle pooling manually
        )
        
        # Get feature dimension (e.g., 2048 for ResNet50)
        self.feat_dim = self.backbone.num_features
        
        # The Embedding Head (The "Bottleneck")
        self.bn1 = nn.BatchNorm2d(self.feat_dim)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(self.feat_dim * 7 * 7, embedding_dim) # Assuming 7x7 spatial output
        self.bn2 = nn.BatchNorm1d(embedding_dim)

    def forward(self, x):
        # x shape: [Batch, 3, 112, 112]
        
        features = self.backbone(x) # Output: [Batch, 2048, 4, 4] for 112 input usually
        
        # Flatten
        features = features.view(features.size(0), -1)
        
        # Project to Embedding Space
        # Note: In a full ArcFace model, this structure varies slightly. 
        # This is a standard ResNet-Embedding adapter.
        x = self.fc(features)
        x = self.bn2(x)
        
        # L2 Normalization (Crucial for Identity)
        # Embeddings map to a hypersphere surface.
        return torch.nn.functional.normalize(x, p=2, dim=1)