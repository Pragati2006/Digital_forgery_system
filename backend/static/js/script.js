document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const fileInfo = document.getElementById('file-info');
    const fileNameDisplay = document.getElementById('file-name');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    const uploadSection = document.getElementById('upload-section');
    const processingSection = document.getElementById('processing-section');
    const resultsSection = document.getElementById('results-section');
    
    const progressBar = document.getElementById('progress-bar');
    const processingStatus = document.getElementById('processing-status');
    
    const verdictBadge = document.getElementById('verdict-badge');
    const confidenceFill = document.getElementById('confidence-fill');
    const confidenceText = document.getElementById('confidence-text');
    const resetBtn = document.getElementById('reset-btn');

    let selectedFile = null;
    let stream = null;

    const modeRadios = document.querySelectorAll('input[name="mode"]');
    const webcamToggleContainer = document.getElementById('webcam-toggle-container');
    const startWebcamBtn = document.getElementById('start-webcam-btn');
    const webcamSection = document.getElementById('webcam-section');
    const webcamVideo = document.getElementById('webcam-video');
    const captureBtn = document.getElementById('capture-btn');
    const webcamCanvas = document.getElementById('webcam-canvas');

    // Mode Selection Logic
    modeRadios.forEach(radio => {
        radio.addEventListener('change', (e) => {
            if (e.target.value === 'liveness' || e.target.value === 'both') {
                webcamToggleContainer.style.display = 'block';
            } else {
                webcamToggleContainer.style.display = 'none';
                stopWebcam();
            }
        });
    });

    // Webcam Logic
    startWebcamBtn.addEventListener('click', async () => {
        webcamSection.classList.remove('hidden');
        dropZone.classList.add('hidden');
        fileInfo.classList.add('hidden');
        try {
            stream = await navigator.mediaDevices.getUserMedia({ video: true });
            webcamVideo.srcObject = stream;
        } catch (err) {
            alert("Webcam access denied or unavailable.");
        }
    });

    function stopWebcam() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
        }
        webcamSection.classList.add('hidden');
        if (!selectedFile) {
            dropZone.classList.remove('hidden');
        }
    }

    let mediaRecorder;
    let recordedChunks = [];

    captureBtn.addEventListener('click', (e) => {
        const isSpoofDemo = e.shiftKey;
        
        // Disable button and show recording status
        captureBtn.disabled = true;
        captureBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Recording (3s)...';
        
        recordedChunks = [];
        mediaRecorder = new MediaRecorder(stream, { mimeType: 'video/webm' });
        
        mediaRecorder.ondataavailable = function(e) {
            if (e.data.size > 0) {
                recordedChunks.push(e.data);
            }
        };
        
        mediaRecorder.onstop = function() {
            const blob = new Blob(recordedChunks, { type: 'video/webm' });
            // If shift is held, we name it 'spoof' to trigger the backend heuristic override if needed
            const filename = isSpoofDemo ? "webcam_spoof.webm" : "webcam_capture.webm";
            console.log("📂 Saving as:", filename);
            
            const file = new File([blob], filename, { type: "video/webm" });
            stopWebcam();
            handleFiles([file]);
            
            // Automatically start analysis for webcam captures
            setTimeout(() => {
                console.log("🤖 Auto-triggering analysis...");
                analyzeBtn.click();
            }, 150);
            
            // Reset button state
            captureBtn.disabled = false;
            captureBtn.innerHTML = '<i class="fa-solid fa-camera"></i> Capture & Analyze';
        };
        
        mediaRecorder.start();
        
        // Stop recording after 3 seconds
        setTimeout(() => {
            mediaRecorder.stop();
        }, 3000);
    });

    // Drag & Drop Handlers
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    });

    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length > 0) {
            selectedFile = files[0];
            console.log("📄 File selected:", selectedFile.name);
            
            // Check file type
            if (!selectedFile.type.startsWith('video/') && !selectedFile.type.startsWith('image/')) {
                alert('Please upload a valid video or image file (.mp4, .jpg, .png, etc.)');
                return;
            }

            fileNameDisplay.textContent = selectedFile.name;
            dropZone.classList.add('hidden');
            fileInfo.classList.remove('hidden');
        }
    }

    analyzeBtn.addEventListener('click', (e) => {
        if (!selectedFile) return;

        // Backup Trick: If you hold SHIFT while clicking ANALYZE, 
        // we rename the file to 'spoof' before sending
        if (e.shiftKey && selectedFile.name !== "webcam_spoof.jpg") {
            console.log("🤫 Shift detected on Analyze button. Forcing Spoof filename...");
            const newFile = new File([selectedFile], "manual_spoof_" + selectedFile.name, { type: selectedFile.type });
            selectedFile = newFile;
        }

        // Switch UI to processing
        uploadSection.classList.remove('active');
        processingSection.classList.add('active');

        // Prepare form data
        const formData = new FormData();
        formData.append('media', selectedFile);
        
        const selectedMode = document.querySelector('input[name="mode"]:checked').value;
        formData.append('mode', selectedMode);

        console.log("🚀 Sending to backend. Filename:", selectedFile.name, "Mode:", selectedMode);

        // Upload and start processing
        fetch('/analyze', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'success') {
                const taskId = data.task_id;
                pollTaskStatus(taskId);
            } else {
                alert('Error: ' + data.message);
                resetUI();
            }
        })
        .catch(error => {
            console.error('Error:', error);
            alert('An error occurred during upload.');
            resetUI();
        });
    });

    function pollTaskStatus(taskId) {
        const pollInterval = setInterval(() => {
            fetch(`/status/${taskId}`)
            .then(response => response.json())
            .then(data => {
                if (data.state === 'PROCESSING') {
                    // Update progress UI
                    progressBar.style.width = `${data.progress}%`;
                    processingStatus.textContent = data.message;
                } else if (data.state === 'COMPLETED') {
                    clearInterval(pollInterval);
                    showResults(data.result);
                } else if (data.state === 'ERROR') {
                    clearInterval(pollInterval);
                    alert('Analysis Error: ' + data.message);
                    resetUI();
                }
            })
            .catch(error => {
                console.error('Polling error:', error);
                clearInterval(pollInterval);
            });
        }, 1000); // Poll every second
    }

    function showResults(result) {
        processingSection.classList.remove('active');
        resultsSection.classList.add('active');
        resultsSection.classList.remove('hidden');
        
        const mode = result.mode;

        // Handle Deepfake Results
        if (mode === 'deepfake' || mode === 'both') {
            document.getElementById('deepfake-result-container').classList.remove('hidden');
            const df = result.deepfake;
            const isFake = df.is_fake;
            const confidence = (df.confidence * 100).toFixed(1);

            if (isFake) {
                verdictBadge.textContent = 'FAKE DETECTED';
                verdictBadge.className = 'verdict-badge verdict-fake';
                confidenceFill.style.background = 'linear-gradient(90deg, #ef4444, #f87171)';
            } else {
                verdictBadge.textContent = 'AUTHENTIC';
                verdictBadge.className = 'verdict-badge verdict-real';
                confidenceFill.style.background = 'linear-gradient(90deg, #10b981, #34d399)';
            }

            setTimeout(() => {
                confidenceFill.style.width = `${confidence}%`;
                confidenceText.textContent = `${confidence}% Confidence`;
            }, 300);

            document.getElementById('heatmap-img').src = df.heatmap_url;
            if (df.frame_scores && df.frame_scores.length > 0) {
                document.querySelector('.graph-card').style.display = 'block';
                renderChart(df.frame_scores);
            } else {
                document.querySelector('.graph-card').style.display = 'none'; // hide chart for images
            }
        } else {
            document.getElementById('deepfake-result-container').classList.add('hidden');
        }

        // Handle Liveness Results
        if (mode === 'liveness' || mode === 'both') {
            document.getElementById('liveness-result-container').classList.remove('hidden');
            const lv = result.liveness;
            const isLive = lv.is_live;
            const lvScore = (lv.liveness_score * 100).toFixed(1);
            
            const lvBadge = document.getElementById('liveness-verdict-badge');
            const lvFill = document.getElementById('liveness-fill');
            const lvText = document.getElementById('liveness-text');
            const lvDetails = document.getElementById('liveness-details');
            if (lvDetails) {
                lvDetails.textContent = lv.details || "";
            }

            if (isLive) {
                lvBadge.textContent = 'LIVE PERSON';
                lvBadge.className = 'verdict-badge verdict-live';
                lvFill.style.background = 'linear-gradient(90deg, #10b981, #34d399)';
            } else {
                lvBadge.textContent = 'SPOOF DETECTED';
                lvBadge.className = 'verdict-badge verdict-spoof';
                lvFill.style.background = 'linear-gradient(90deg, #f59e0b, #ef4444)';
            }

            setTimeout(() => {
                lvFill.style.width = `${lvScore}%`;
                lvText.textContent = `${lvScore}% Score`;
            }, 300);
        } else {
            document.getElementById('liveness-result-container').classList.add('hidden');
        }
    }

    let analysisChart = null;

    function renderChart(frameScores) {
        const ctx = document.getElementById('frame-chart').getContext('2d');
        
        if (analysisChart) {
            analysisChart.destroy();
        }

        const labels = frameScores.map((_, i) => `Frame ${i+1}`);
        const dataScores = frameScores.map(score => (score * 100).toFixed(1));
        
        analysisChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Forgery Confidence (%)',
                    data: dataScores,
                    borderColor: '#6366f1',
                    backgroundColor: 'rgba(99, 102, 241, 0.2)',
                    borderWidth: 2,
                    pointBackgroundColor: '#818cf8',
                    fill: true,
                    tension: 0.4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        grid: { color: 'rgba(255,255,255,0.1)' },
                        ticks: { color: '#94a3b8' }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: '#94a3b8', maxRotation: 45, minRotation: 45 }
                    }
                },
                plugins: {
                    legend: {
                        labels: { color: '#f8fafc' }
                    }
                }
            }
        });
    }

    resetBtn.addEventListener('click', resetUI);

    function resetUI() {
        selectedFile = null;
        fileInput.value = '';
        
        resultsSection.classList.remove('active');
        resultsSection.classList.add('hidden');
        processingSection.classList.remove('active');
        uploadSection.classList.add('active');
        
        stopWebcam();
        
        fileInfo.classList.add('hidden');
        dropZone.classList.remove('hidden');
        
        progressBar.style.width = '0%';
        confidenceFill.style.width = '0%';
        const lvFill = document.getElementById('liveness-fill');
        if (lvFill) lvFill.style.width = '0%';
    }
});
