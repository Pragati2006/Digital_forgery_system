import cv2
import numpy as np
import mediapipe as mp
import torch
from torchvision import transforms
from PIL import Image

mp_face_detection = mp.solutions.face_detection

# Standard ImageNet normalization used during training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def crop_face(image, face_detection_model):
    """
    Detects the main face in an image and crops it with a 20% margin.
    If no face is found, returns the original image.
    """
    results = face_detection_model.process(image)
    if not results.detections:
        return image # fallback to full frame
    
    # Get bounding box of the first detected face
    bboxC = results.detections[0].location_data.relative_bounding_box
    h, w, _ = image.shape
    xmin = int(bboxC.xmin * w)
    ymin = int(bboxC.ymin * h)
    width = int(bboxC.width * w)
    height = int(bboxC.height * h)
    
    # Add 20% padding
    pad_x = int(width * 0.2)
    pad_y = int(height * 0.2)
    
    xmin = max(0, xmin - pad_x)
    ymin = max(0, ymin - pad_y)
    xmax = min(w, xmin + width + 2 * pad_x)
    ymax = min(h, ymin + height + 2 * pad_y)
    
    cropped = image[ymin:ymax, xmin:xmax]
    if cropped.size == 0:
        return image
    return cropped

# --- IMAGE PREPROCESSING CONFIGURATION ---
# If your Image model predicts everything as Fake, it was likely trained with
# slightly different preprocessing than your Video model. Toggle these to match your training code:
IMAGE_USE_FULL_FRAME = True  # Try setting to True if you didn't use MediaPipe face crop during image training
IMAGE_USE_BGR = False         # Try setting to True if you used cv2.imread without converting to RGB during training

def process_image(image_path, crop=True):
    """
    Reads an image, optionally crops the face, and applies training transforms.
    Returns: PyTorch Tensor of shape [1, 3, 224, 224]
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read uploaded image at {image_path}. File might be corrupted.")
        
    if not IMAGE_USE_BGR:
        image_to_process = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_to_process = image
    
    if crop and not IMAGE_USE_FULL_FRAME:
        with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
            face = crop_face(image_to_process, face_detection)
    else:
        face = image_to_process
        
    face_pil = Image.fromarray(face)
    tensor = transform(face_pil).unsqueeze(0) # Add batch dimension -> [1, 3, 224, 224]
    return tensor

def process_video(video_path, sequence_length=15):
    """
    Reads a video, extracts `sequence_length` uniformly spaced frames, crops faces,
    and applies training transforms.
    Returns: PyTorch Tensor of shape [1, sequence_length, 3, 224, 224]
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open uploaded video at {video_path}. File might be corrupted.")
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate uniformly spaced frame indices
    if total_frames > 0:
        indices = np.linspace(0, total_frames - 1, sequence_length, dtype=int)
    else:
        indices = np.zeros(sequence_length, dtype=int)
        
    frames = []
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                # If reading fails, just duplicate the last successful frame later
                continue
                
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face = crop_face(frame_rgb, face_detection)
            
            face_pil = Image.fromarray(face)
            tensor = transform(face_pil)
            frames.append(tensor)
            
    cap.release()
    
    # In case of broken video or extremely short video, pad frames to strictly match sequence_length
    while len(frames) < sequence_length:
        if len(frames) > 0:
            frames.append(frames[-1].clone())
        else:
            # Absolute fallback if video was completely unreadable
            frames.append(torch.zeros((3, 224, 224)))
            
    # Stack into a sequence tensor and add batch dimension
    video_tensor = torch.stack(frames[:sequence_length]).unsqueeze(0) # [1, 15, 3, 224, 224]
    return video_tensor
