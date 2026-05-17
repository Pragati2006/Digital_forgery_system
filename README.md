# Digital Forgery & Deepfake Detection System

A comprehensive, state-of-the-art Deepfake and Liveness Detection web application designed to identify AI-manipulated media and prevent physical spoofing attacks in real-time.

## 🚀 Features

*   **Image Deepfake Detection:** Utilizes a fine-tuned EfficientNet-B0 Convolutional Neural Network (CNN) to analyze spatial artifacts in static images.
*   **Video Deepfake Detection:** Uses a hybrid LRCN architecture (EfficientNet-B0 feature extractor + LSTM temporal sequence modeling) to track inconsistencies across 15 uniformly spaced video frames.
*   **Multi-Factor Liveness Detection:** Employs MediaPipe Face Mesh to perform real-time anti-spoofing checks on a 3-second webcam recording, ensuring the user is a live human. Checks include:
    *   **Blink Detection** (Eye Aspect Ratio / EAR)
    *   **Head Movement** (3D Pose Estimation: Yaw & Pitch)
    *   **Texture Analysis** (Laplacian Variance to detect flat screens or printed photos)
*   **Combined Verification:** Runs multi-factor Liveness checks followed by Deepfake analysis for maximum security.
*   **Modular Architecture:** Cleanly separated backend logic with dynamic routing for image and video tensors.

## 🛠️ Technology Stack

*   **Frontend:** Vanilla JavaScript, HTML5, CSS3, MediaRecorder API (for 3-second `.webm` capture), Chart.js (for frame-by-frame confidence graphs).
*   **Backend:** Flask (Python), Werkzeug (async task handling).
*   **AI/Deep Learning:** PyTorch, `torchvision`, `timm` (PyTorch Image Models).
*   **Computer Vision:** OpenCV (cv2) for frame extraction and texture analysis, Google MediaPipe for face cropping and 468-point 3D facial landmarks.

## 📁 Project Structure

```text
MDC Project/
├── backend/
│   ├── app.py                   # Main Flask application and API routing
│   ├── models/                  # Directory for retrained .pth weights
│   │   ├── best_image_model.pth
│   │   └── best_video_model.pth
│   ├── inference/
│   │   ├── engine.py            # Global model loading and GPU routing
│   │   ├── architectures.py     # Defines CNN and LSTM neural networks
│   │   └── liveness.py          # MediaPipe EAR & Pose anti-spoofing logic
│   ├── utils/
│   │   └── preprocess.py        # Pipeline for ImageNet transforms & Face Cropping
│   ├── static/                  # CSS, JS, and uploads
│   └── templates/
│       └── index.html           # Modern UI
└── Docs/                        # Project documentation files
```

## ⚙️ Installation & Setup

1. **Clone the repository and navigate to the backend directory:**
   ```bash
   cd MDC Project/backend
   ```

2. **Install dependencies:**
   Ensure you have Python 3.9+ installed.
   ```bash
   pip install -r requirements.txt
   ```
   *(Make sure PyTorch is installed with CUDA support if you have an NVIDIA GPU for faster inference).*

3. **Place your trained weights:**
   Move your `best_image_model.pth` and `best_video_model.pth` files into the `backend/models/` directory.

4. **Run the server:**
   ```bash
   python app.py
   ```

5. **Access the Web UI:**
   Open your browser and navigate to `http://127.0.0.1:5000`.

## 🧠 How the AI Models Work

*   **Image Processing:** Images are fed directly into EfficientNet-B0 (Full-frame RGB) to maintain the exact distribution seen during training.
*   **Video Processing:** Videos are split into 15 frames. MediaPipe locates the face, crops it with a 20% margin, and passes the sequence through EfficientNet to an LSTM layer, analyzing temporal flickering.
*   **Liveness Processing:** The webcam records a 3-second `.webm` file. MediaPipe extracts facial landmarks. If the distance between eyelids drops below a threshold (EAR), a blink is registered. If the distance from the nose to the cheeks shifts, natural head yaw is registered.

## 📝 License
This is an educational project designed for college-level demonstration. 
