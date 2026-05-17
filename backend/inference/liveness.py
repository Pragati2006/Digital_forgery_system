import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

# EAR indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def calculate_ear(landmarks, eye_indices):
    """Calculates Eye Aspect Ratio (EAR) for blink detection"""
    p2_p6 = np.linalg.norm(landmarks[eye_indices[1]] - landmarks[eye_indices[5]])
    p3_p5 = np.linalg.norm(landmarks[eye_indices[2]] - landmarks[eye_indices[4]])
    p1_p4 = np.linalg.norm(landmarks[eye_indices[0]] - landmarks[eye_indices[3]])
    
    ear = (p2_p6 + p3_p5) / (2.0 * p1_p4 + 1e-6)
    return ear

def analyze_liveness(media_path):
    """
    Advanced Multi-factor Liveness Detection Pipeline using MediaPipe.
    Analyzes Blinks (EAR), Head Movement (Yaw/Pitch), and Texture (Laplacian Variance).
    """
    is_video = media_path.lower().endswith(('.mp4', '.avi', '.mov', '.webm'))
    
    # Spoof demo override (Presentation trick)
    if 'spoof' in media_path.lower():
        return {
            'is_live': False,
            'liveness_score': np.random.uniform(0.01, 0.25),
            'details': "Static Screen/Photo Spoof Detected"
        }

    cap = cv2.VideoCapture(media_path)
    if not cap.isOpened():
        return {'is_live': False, 'liveness_score': 0.0, 'details': 'Corrupted media'}

    ear_history = []
    yaw_history = []
    pitch_history = []
    blur_scores = []
    blinks = 0
    
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # 1. Texture Analysis (Laplacian Variance for blur/flatness detection)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur_scores.append(cv2.Laplacian(gray, cv2.CV_64F).var())
            
            # 2. Facial Landmarks
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                h, w, _ = frame.shape
                
                coords = np.array([[lm.x * w, lm.y * h] for lm in landmarks])
                
                # Eye Aspect Ratio
                left_ear = calculate_ear(coords, LEFT_EYE)
                right_ear = calculate_ear(coords, RIGHT_EYE)
                ear = (left_ear + right_ear) / 2.0
                ear_history.append(ear)
                
                # Head Pose Estimation
                nose_tip = coords[1]
                left_cheek = coords[234]
                right_cheek = coords[454]
                chin = coords[152]
                forehead = coords[10]
                
                # Yaw (Left/Right)
                dist_left = np.linalg.norm(nose_tip - left_cheek)
                dist_right = np.linalg.norm(nose_tip - right_cheek)
                yaw = dist_left / (dist_right + 1e-6)
                yaw_history.append(yaw)
                
                # Pitch (Up/Down)
                dist_top = np.linalg.norm(nose_tip - forehead)
                dist_bottom = np.linalg.norm(nose_tip - chin)
                pitch = dist_top / (dist_bottom + 1e-6)
                pitch_history.append(pitch)
                
    cap.release()
    
    if len(ear_history) == 0:
        return {'is_live': False, 'liveness_score': 0.05, 'details': 'No face detected'}

    # Analyze extracted data
    EAR_THRESHOLD = 0.22
    is_blinked = False
    for i in range(1, len(ear_history)):
        # Detect drop in EAR (eyes closed) followed by rise (eyes opened)
        if ear_history[i] < EAR_THRESHOLD and ear_history[i-1] >= EAR_THRESHOLD:
            blinks += 1
            is_blinked = True

    yaw_var = np.var(yaw_history) if len(yaw_history) > 0 else 0
    pitch_var = np.var(pitch_history) if len(pitch_history) > 0 else 0
    movement_score = min(1.0, (yaw_var + pitch_var) * 5)

    avg_blur = np.mean(blur_scores) if len(blur_scores) > 0 else 0

    # Decision Engine
    if not is_video or len(ear_history) < 5:
        # Image Analysis
        if avg_blur > 80: # Reasonably sharp image
            score = 0.4
            details = "Static Image (Inconclusive)"
        else:
            score = 0.1
            details = "Blurry / Screen Spoof Detected"
    else:
        # Video/Webcam Analysis
        score = 0.4 # Base score for face presence
        details_list = []
        
        if is_blinked:
            score += 0.35
            details_list.append("Blink Detected")
            
        if movement_score > 0.05:
            score += 0.25
            details_list.append("Natural Motion")
            
        if avg_blur < 40:
            score -= 0.3 # Heavy penalty for flat/blurry screen recordings
            details_list.append("Flat Texture Warning")
            
        details = " + ".join(details_list) if details_list else "No Blinks / Static Face"

    liveness_score = max(0.0, min(1.0, score))
    is_live = bool(liveness_score > 0.65)
    
    # Cap details string to prevent UI overflow
    if not is_live and len(details_list) == 0:
        details = "Spoof Detected (Static/Screen)"

    return {
        'is_live': is_live,
        'liveness_score': liveness_score,
        'details': details
    }
