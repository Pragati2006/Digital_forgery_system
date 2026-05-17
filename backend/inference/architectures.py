import torch
import torch.nn as nn
import torchvision.models as models
import timm

def get_image_model(num_classes=2):
    """
    Returns a standard torchvision EfficientNet-B0 modified for binary classification.
    This exactly matches the state_dict keys (e.g., 'features.0.0.weight', 'classifier.1.weight').
    """
    model = models.efficientnet_b0(pretrained=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

class VideoDeepfakeModel(nn.Module):
    def __init__(self, num_classes=2, hidden_size=256, num_layers=1):
        super().__init__()
        # Load timm EfficientNet-B0 for spatial feature extraction
        self.cnn = timm.create_model('efficientnet_b0', pretrained=False)
        in_features = self.cnn.classifier.in_features
        # Replace the classifier to act as a feature extractor
        self.cnn.classifier = nn.Identity() 
        
        # LSTM for temporal sequence modeling
        self.lstm = nn.LSTM(in_features, hidden_size, num_layers, batch_first=True)
        # Final classifier
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()
        x = x.view(batch_size * seq_len, c, h, w)
        
        features = self.cnn(x) 
        features = features.view(batch_size, seq_len, -1)
        
        lstm_out, _ = self.lstm(features) 
        
        frame_logits = self.fc(lstm_out) 
        final_out = frame_logits[:, -1, :] 
        
        return final_out, frame_logits
