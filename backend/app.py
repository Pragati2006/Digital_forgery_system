import os
import uuid
import time
import threading
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from inference.engine import load_models, predict_image, predict_video, analyze_liveness

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
MODELS_FOLDER = 'models'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'jpg', 'jpeg', 'png', 'webm'}

# Ensure required directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# In-memory database for task polling
tasks = {}

# Pre-warm models at startup so first prediction is instant
print("Pre-warming AI models...")
load_models(models_dir=MODELS_FOLDER)
print("Models ready.")

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'media' not in request.files:
        return jsonify({'status': 'error', 'message': 'No media file part'}), 400
    
    file = request.files['media']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        # Unique name to avoid conflicts
        unique_id = str(uuid.uuid4())
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{unique_id}_{filename}")
        file.save(save_path)
        
        mode = request.form.get('mode', 'deepfake')
        
        # Initialize task
        tasks[unique_id] = {
            'state': 'PROCESSING',
            'progress': 0,
            'message': f'File uploaded, initializing {mode.upper()} engine...',
            'result': None,
            'mode': mode
        }
        
        # Start background processing
        thread = threading.Thread(target=background_analysis, args=(unique_id, save_path, mode))
        thread.start()
        
        return jsonify({'status': 'success', 'task_id': unique_id})
    else:
        return jsonify({'status': 'error', 'message': 'Invalid file type'}), 400

@app.route('/status/<task_id>', methods=['GET'])
def status(task_id):
    if task_id in tasks:
        return jsonify(tasks[task_id])
    return jsonify({'status': 'error', 'message': 'Task not found'}), 404

def background_analysis(task_id, media_path, mode):
    try:
        is_video = media_path.lower().endswith(('.mp4', '.avi', '.mov', '.webm'))
        
        # Step 1: Initialization
        tasks[task_id]['progress'] = 20
        tasks[task_id]['message'] = 'Extracting media using OpenCV & MediaPipe...'
        
        # Step 2: Inference
        tasks[task_id]['progress'] = 60
        tasks[task_id]['message'] = 'Running AI Models...'
        
        deepfake_result = None
        liveness_result = None
        
        if mode in ['deepfake', 'both']:
            # Automatically route to correct model based on file type
            if is_video:
                deepfake_result = predict_video(media_path)
            else:
                deepfake_result = predict_image(media_path)
            
        if mode in ['liveness', 'both']:
            liveness_result = analyze_liveness(media_path)
        
        tasks[task_id]['progress'] = 100
        tasks[task_id]['message'] = 'Analysis Complete!'
        tasks[task_id]['state'] = 'COMPLETED'
        tasks[task_id]['result'] = {
            'mode': mode,
            'deepfake': deepfake_result,
            'liveness': liveness_result
        }
        
    except Exception as e:
        tasks[task_id]['state'] = 'ERROR'
        tasks[task_id]['message'] = str(e)
    finally:
        pass

if __name__ == '__main__':
    # debug=False prevents the reloader from loading the models twice
    app.run(debug=False, port=5000, threaded=True)
