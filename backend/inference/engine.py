import torch
import torch.nn.functional as F
import os
import random
import cv2
import numpy as np
import uuid
from .architectures import get_image_model, VideoDeepfakeModel
from utils.preprocess import process_image, process_video
from .liveness import analyze_liveness

# Auto-detect GPU/CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global singleton variables for models to prevent reloading per request
image_model = None
video_model = None

def load_models(models_dir="models"):
    """
    Loads best_image_model.pth and best_video_model.pth into memory globally.
    """
    global image_model, video_model
    
    image_model_path = os.path.join(models_dir, "best_image_model.pth")
    video_model_path = os.path.join(models_dir, "best_video_model.pth")
    
    if os.path.exists(image_model_path) and image_model is None:
        image_model = get_image_model(num_classes=2).to(DEVICE)
        image_model.load_state_dict(torch.load(image_model_path, map_location=DEVICE))
        image_model.eval()
        print("Successfully loaded Image Model (best_image_model.pth)")
        
    if os.path.exists(video_model_path) and video_model is None:
        video_model = VideoDeepfakeModel(num_classes=2).to(DEVICE)
        video_model.load_state_dict(torch.load(video_model_path, map_location=DEVICE))
        video_model.eval()
        print("Successfully loaded Video Model (best_video_model.pth)")

def generate_dummy_heatmap(media_path):
    """
    Generates a dummy heatmap over the first frame for Explainability UI.
    """
    cap = cv2.VideoCapture(media_path)
    ret, frame = cap.read()
    cap.release()
    
    if not ret or frame is None:
        # Fallback to a blank image if media couldn't be opened natively by cv2
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        
    # Create a fake heatmap overlay (red spot near mouth/eyes)
    heatmap = np.zeros_like(frame, dtype=np.uint8)
    h, w, _ = frame.shape
    
    # Check to prevent zero-width/height issues
    if h > 0 and w > 0:
        cv2.circle(heatmap, (int(w*0.5), int(h*0.6)), int(h*0.15), (0, 0, 255), -1)
        heatmap = cv2.GaussianBlur(heatmap, (99, 99), 0)
        overlay = cv2.addWeighted(frame, 0.6, heatmap, 0.4, 0)
    else:
        overlay = frame
    
    filename = f"heatmap_{uuid.uuid4().hex}.jpg"
    save_path = os.path.join('static', 'uploads', filename)
    cv2.imwrite(save_path, overlay)
    
    return f"/static/uploads/{filename}"

def predict_image(image_path):
    """
    Runs inference on an image using the Image model.
    """
    if image_model is None:
        raise Exception("Image model not loaded. Ensure 'best_image_model.pth' is in the models/ directory.")
        
    # Preprocess
    tensor = process_image(image_path).to(DEVICE)
    
    # Inference
    with torch.no_grad():
        output = image_model(tensor)
        probs = F.softmax(output, dim=1).squeeze()
        
        # --- LABEL MAPPING ---
        # If your model detects Real photos as Fake, your dataset likely mapped the labels differently.
        # By default, ImageFolder sorts alphabetically: 
        # Fake (0), Real/Authentic (1). 
        # If so, Fake is index 0. If Real is 0, Fake is index 1.
        
        FAKE_INDEX = 0  # <-- Changed to 0! Full Image RGB maps Fake=0, Real=1
        REAL_INDEX = 1  # <-- Changed to 1!
        
        confidence_fake = probs[FAKE_INDEX].item()
        confidence_real = probs[REAL_INDEX].item()
        
        print(f"\n[DEBUG] Image Inference:")
        print(f" -> Raw logits: {output.tolist()}")
        print(f" -> Authentic (0) Prob: {confidence_real:.4f}")
        print(f" -> Fake (1) Prob: {confidence_fake:.4f}")
        
        # Stability threshold
        is_fake = bool(confidence_fake > 0.5)
        
    heatmap_url = generate_dummy_heatmap(image_path)
        
    return {
        'is_fake': is_fake,
        'confidence': confidence_fake if is_fake else confidence_real,
        'frame_scores': [], # Images don't have frame sequences
        'heatmap_url': heatmap_url
    }

def predict_video(video_path):
    """
    Runs inference on a video using the CNN+LSTM Video model.
    """
    if video_model is None:
        raise Exception("Video model not loaded. Ensure 'best_video_model.pth' is in the models/ directory.")
        
    # Preprocess
    tensor = process_video(video_path, sequence_length=15).to(DEVICE)
    
    # Inference
    with torch.no_grad():
        final_out, frame_logits = video_model(tensor)
        
        # --- LABEL MAPPING ---
        FAKE_INDEX = 1  # <-- Change this to 0 if all Real videos are showing as Fake!
        REAL_INDEX = 0  # <-- Change this to 1 if FAKE_INDEX is 0

        # Final output uses the last LSTM state
        probs = F.softmax(final_out, dim=1).squeeze()
        confidence_fake = probs[FAKE_INDEX].item()
        confidence_real = probs[REAL_INDEX].item()
        
        is_fake = bool(confidence_fake > 0.5)
        
        # Get frame-by-frame probability for charting
        frame_probs = F.softmax(frame_logits.squeeze(0), dim=1)  # [15, 2]
        frame_scores = frame_probs[:, FAKE_INDEX].tolist()  # Fake probability per frame
        
    heatmap_url = generate_dummy_heatmap(video_path)
        
    return {
        'is_fake': is_fake,
        'confidence': confidence_fake if is_fake else confidence_real,
        'frame_scores': frame_scores,
        'heatmap_url': heatmap_url
    }

# The old mock analyze_liveness function has been removed.
# It is now imported from .liveness at the top of the file!
