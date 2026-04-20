import os
import cv2
import threading
import time
import json
from datetime import datetime
from flask import Flask, Response, render_template_string, jsonify
from ultralytics import YOLO
import torch
# -------------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------------
app = Flask(__name__)
# === VIDEO SOURCES ===
VIDEO_SOURCES = [
    {"id": 0, "name": "Fire Cam", "path": "videos/fire.mp4"},
    {"id": 1, "name": "Jungle Cam", "path": "videos/jungle.mp4"},
    {"id": 2, "name": "Battery Cam", "path": "videos/battery.mp4"},
    {"id": 3, "name": "Transformer", "path": "videos/Transformer.mp4"},
    {"id": 4, "name": "Windmill Cam", "path": "videos/windmill.mp4"},
]

MODEL_PATH = "model/best.pt"
LOG_FILE = "fire_log.jsonl"

# === DETECTION SETTINGS ===
CONF_THRESHOLD = 0.22
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Global State Variables
camera = None
is_running = False
detection_enabled = True
active_video_id = 0
lock = threading.Lock()

# Alert State
fire_alert_active = False   
fire_log_written = False    
# -------------------------------------------------------------------------
# MODEL LOADING
# -------------------------------------------------------------------------
try:
    print(f"Loading Model: {MODEL_PATH} on {DEVICE}")
    model = YOLO(MODEL_PATH).to(DEVICE)
    print(f"✅ Model loaded on {DEVICE}.")
except Exception as e:
    print(f"⚠️ Error loading model: {e}")
    model = YOLO('yolov8n.pt').to(DEVICE) 
# -------------------------------------------------------------------------
# HELPER: JSONL LOGGER
# -------------------------------------------------------------------------
def log_fire_event(confidence):
    global fire_log_written, active_video_id
    if not fire_log_written:
        source_name = VIDEO_SOURCES[active_video_id]["name"]
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "event": "FIRE DETECTED",
            "confidence": f"{float(confidence):.2f}",
            "source": source_name
        }
        try:
            with open(LOG_FILE, "a") as f:
                f.write(json.dumps(entry) + "\n")
            print(f"📝 LOGGED: {entry}")
            fire_log_written = True
        except Exception as e:
            print(f"Logging Error: {e}")
# -------------------------------------------------------------------------
# VIDEO PROCESSING
# -------------------------------------------------------------------------
def generate_frames():
    global camera, is_running, fire_alert_active, detection_enabled
    
    while True:
        with lock:
            if not is_running:
                time.sleep(0.1) # Wait for start
                continue
                
            if camera is None or not camera.isOpened():
                time.sleep(0.1)
                continue
                
            success, frame = camera.read()
            
            # Loop Video Logic
            if not success:
                camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = camera.read()
                if not success: 
                    time.sleep(0.1)
                    continue
            
            final_image = frame
            # --- AI INFERENCE (Only if enabled) ---
            if detection_enabled:
                # Optimized inference on device
                results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False, device=DEVICE)
                
                # --- DETECTION LOGIC ---
                frame_has_fire = False
                highest_conf = 0.0
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id].lower()
                    conf = float(box.conf[0])
                    
                    if "fire" in class_name or "smoke" in class_name:
                        frame_has_fire = True
                        highest_conf = max(highest_conf, conf)
                
                # --- TRIGGER ACTIONS ---
                if frame_has_fire:
                    log_fire_event(highest_conf)
                    if not fire_alert_active:
                        fire_alert_active = True
                
                # Draw Boxes on the frame
                final_image = results[0].plot()
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', final_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_bytes = buffer.tobytes()
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
# -------------------------------------------------------------------------
# UI TEMPLATE
# -------------------------------------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AEGIS | NEURAL COMMAND</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Rajdhani:wght@300;500;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --neon-blue: #00f2ff;
            --neon-green: #39ff14;
            --neon-red: #ff3131;
            --bg-dark: #020617;
            --glass-bg: rgba(15, 23, 42, 0.85);
            --glass-border: rgba(0, 242, 255, 0.2);
        }

        body { 
            background-color: var(--bg-dark); 
            color: #f1f1f1; 
            font-family: 'Rajdhani', sans-serif; 
            overflow: hidden; 
            height: 100vh; 
            margin: 0; 
            background-image: 
                radial-gradient(circle at 50% 50%, rgba(0, 242, 255, 0.05) 0%, transparent 80%),
                linear-gradient(rgba(0, 242, 255, 0.02) 1px, transparent 1px),
                linear-gradient(90deg, rgba(0, 242, 255, 0.02) 1px, transparent 1px);
            background-size: 100% 100%, 30px 30px, 30px 30px;
        }

        .dashboard-container {
            display: flex;
            flex-direction: column;
            height: 100vh;
            width: 100vw;
        }

        /* --- FUTURISTIC TOP NAV --- */
        .top-nav {
            background: var(--glass-bg);
            backdrop-filter: blur(15px);
            border-bottom: 2px solid var(--neon-blue);
            padding: 10px 30px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            z-index: 1000;
            box-shadow: 0 4px 30px rgba(0, 242, 255, 0.1);
        }

        .brand-section {
            display: flex;
            align-items: center;
            gap: 15px;
        }

        .brand-logo {
            font-family: 'Orbitron', sans-serif;
            font-weight: 700;
            letter-spacing: 2px;
            color: #fff;
            text-shadow: 0 0 10px var(--neon-blue);
        }

        .video-tabs {
            display: flex;
            gap: 15px;
            overflow-x: auto;
            scrollbar-width: none;
            padding: 5px;
        }
        .video-tabs::-webkit-scrollbar { display: none; }

        .tab-btn {
            background: rgba(0,0,0,0.4);
            border: 1px solid var(--glass-border);
            color: var(--neon-blue);
            padding: 10px 25px;
            border-radius: 4px;
            font-family: 'Orbitron', sans-serif;
            font-size: 0.8rem;
            letter-spacing: 1px;
            transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
            cursor: pointer;
            position: relative;
            overflow: hidden;
        }

        .tab-btn::before {
            content: '';
            position: absolute;
            top: 0; left: -100%; width: 100%; height: 100%;
            background: linear-gradient(90deg, transparent, rgba(0, 242, 255, 0.2), transparent);
            transition: 0.5s;
        }

        .tab-btn:hover::before { left: 100%; }

        .tab-btn:hover {
            color: white;
            box-shadow: 0 0 15px var(--neon-blue);
            transform: translateY(-2px);
        }

        .tab-btn.active {
            background: var(--neon-blue);
            color: var(--bg-dark);
            border-color: #fff;
            box-shadow: 0 0 25px var(--neon-blue);
            font-weight: 700;
        }

        /* --- MAIN VIEWPORT --- */
        .main-viewport {
            flex: 1;
            position: relative;
            background: #000;
            display: flex;
            justify-content: center;
            align-items: center;
            overflow: hidden;
            border: 1px solid var(--glass-border);
            margin: 10px;
            border-radius: 8px;
        }

        .video-wrapper {
            position: relative;
            width: 100%;
            height: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        .video-feed {
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
            filter: contrast(1.1) brightness(1.1);
        }

        /* Scanline Effect */
        .viewport-hud {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            pointer-events: none;
            background: linear-gradient(rgba(18, 16, 16, 0) 50%, rgba(0, 0, 0, 0.2) 50%), linear-gradient(90deg, rgba(255, 0, 0, 0.03), rgba(0, 255, 0, 0.01), rgba(0, 0, 255, 0.03));
            background-size: 100% 4px, 3px 100%;
            z-index: 100;
            opacity: 0.3;
        }

        /* HUD CORNERS */
        .hud-corner {
            position: absolute;
            width: 40px; height: 40px;
            border: 2px solid var(--neon-blue);
            z-index: 150;
        }
        .top-left { top: 20px; left: 20px; border-right: none; border-bottom: none; }
        .top-right { top: 20px; right: 20px; border-left: none; border-bottom: none; }
        .bottom-left { bottom: 20px; left: 20px; border-right: none; border-top: none; }
        .bottom-right { bottom: 20px; right: 20px; border-left: none; border-top: none; }

        /* --- RED ALERT --- */
        .red-alert-boundary {
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            pointer-events: none;
            z-index: 400;
            border: 0px solid var(--neon-red);
            transition: all 0.3s;
        }

        .alert-active .red-alert-boundary {
            border-width: 20px;
            animation: frantic-pulse 0.5s infinite;
            box-shadow: inset 0 0 100px rgba(255, 49, 49, 0.5);
        }

        @keyframes frantic-pulse {
            0% { border-color: rgba(255, 49, 49, 0.4); opacity: 0.5; }
            50% { border-color: rgba(255, 49, 49, 1); opacity: 1; }
            100% { border-color: rgba(255, 49, 49, 0.4); opacity: 0.5; }
        }

        /* --- FLOATING CONTROLS --- */
        .floating-controls {
            position: absolute;
            bottom: 40px;
            right: 40px;
            display: flex;
            gap: 20px;
            z-index: 1000;
        }

        .control-btn {
            width: 60px;
            height: 60px;
            border-radius: 4px;
            background: rgba(0, 0, 0, 0.8);
            border: 1px solid var(--neon-blue);
            color: var(--neon-blue);
            font-size: 1.5rem;
            cursor: pointer;
            transition: all 0.3s;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 15px rgba(0, 242, 255, 0.2);
            clip-path: polygon(15% 0%, 100% 0%, 100% 85%, 85% 100%, 0% 100%, 0% 15%);
        }

        .control-btn:hover {
            background: var(--neon-blue);
            color: var(--bg-dark);
            transform: scale(1.1) rotate(5deg);
            box-shadow: 0 0 30px var(--neon-blue);
        }

        .control-btn.active {
            border-color: var(--neon-green);
            color: var(--neon-green);
            box-shadow: 0 0 20px var(--neon-green);
        }

        /* --- SIDE DRAWER --- */
        .side-drawer {
            position: fixed;
            top: 0; right: -450px; width: 450px; height: 100vh;
            background: var(--glass-bg);
            backdrop-filter: blur(25px);
            border-left: 2px solid var(--neon-blue);
            z-index: 2000;
            transition: right 0.5s cubic-bezier(0.85, 0, 0.15, 1);
            display: flex;
            flex-direction: column;
        }
        .side-drawer.open { right: 0; }

        .drawer-header {
            padding: 30px;
            border-bottom: 1px solid var(--glass-border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-family: 'Orbitron', sans-serif;
        }

        /* --- LOADER --- */
        #video-loader {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(2, 6, 23, 0.95);
            backdrop-filter: blur(20px);
            z-index: 2000;
            display: none;
            flex-direction: column;
            justify-content: center;
            align-items: center;
        }

        .glitch-loader {
            font-family: 'Orbitron', sans-serif;
            font-size: 1.5rem;
            color: var(--neon-blue);
            letter-spacing: 5px;
            animation: glitch 1s infinite;
        }

        @keyframes glitch {
            0% { transform: translate(0); }
            20% { transform: translate(-2px, 2px); }
            40% { transform: translate(-2px, -2px); }
            60% { transform: translate(2px, 2px); }
            80% { transform: translate(2px, -2px); }
            100% { transform: translate(0); }
        }

    </style>
</head>
<body onload="initApp()">

    <div class="dashboard-container">
        <nav class="top-nav">
            <div class="brand-section">
                <div class="status-dot"></div>
                <div class="brand-logo h5 mb-0">AEGIS <span style="color:var(--neon-blue)">v2.5</span></div>
            </div>
            
            <div class="video-tabs" id="tab-container"></div>

            <div class="d-flex align-items-center gap-4">
                <div class="text-white-50" style="font-family: 'Orbitron'; font-size: 0.8rem;">
                    CPU_LOAD: <span id="cpu-load" style="color:var(--neon-green)">12%</span>
                </div>
                <span id="current-time" class="text-white-50" style="font-family: monospace; letter-spacing: 2px;">00:00:00</span>
            </div>
        </nav>

        <main class="main-viewport" id="viewport">
            <!-- HUD ELEMENTS -->
            <div class="viewport-hud"></div>
            <div class="hud-corner top-left"></div>
            <div class="hud-corner top-right"></div>
            <div class="hud-corner bottom-left"></div>
            <div class="hud-corner bottom-right"></div>
            <div class="red-alert-boundary"></div>
            
            <div id="video-loader">
                <div class="glitch-loader">RECALIBRATING...</div>
                <div class="mt-3 small text-white-50">SYNCING NEURAL FEED</div>
            </div>

            <div id="fire-popup" style="position: absolute; top: 40px; left: 40px; z-index: 1000; display: none;">
                <div style="background: rgba(255,0,0,0.2); border: 1px solid var(--neon-red); backdrop-filter: blur(10px); padding: 20px; border-radius: 4px; box-shadow: 0 0 30px rgba(255,49,49,0.3);">
                    <div class="d-flex align-items-center gap-3">
                        <i class="fas fa-biohazard fa-2x text-danger animate-pulse"></i>
                        <div>
                            <h4 class="mb-0 fw-bold text-danger">THERMAL ANOMALY</h4>
                            <small class="text-white-50" id="alert-source">SOURCE: CAMERA_01</small>
                        </div>
                    </div>
                </div>
            </div>

            <div class="video-wrapper">
                <img src="/video_feed" class="video-feed" id="mainFeed">
            </div>

            <div class="floating-controls">
                <button class="control-btn" onclick="location.href='/'" title="Return to Launch">
                    <i class="fas fa-power-off"></i>
                </button>
                <button class="control-btn" id="btn-logs" onclick="toggleDrawer()" title="Incident Logs">
                    <i class="fas fa-database"></i>
                </button>
                <button class="control-btn ai-on" id="btn-ai" onclick="toggleAI()" title="Toggle Detection">
                    <i class="fas fa-brain"></i>
                </button>
            </div>
        </main>
    </div>

    <aside class="side-drawer" id="log-drawer">
        <div class="drawer-header">
            <h4 class="mb-0 fw-bold">INCIDENT_DB</h4>
            <button class="btn btn-sm text-white-50" onclick="toggleDrawer()"><i class="fas fa-times fa-lg"></i></button>
        </div>
        <div class="drawer-content" id="log-list"></div>
    </aside>

    <script>
        const VIDEO_SOURCES = [
            {id: 0, name: "FIRE_CAM_01"},
            {id: 1, name: "JUNGLE_SURV"},
            {id: 2, name: "BATTERY_SEC"},
            {id: 3, name: "TRANS_MONITOR"},
            {id: 4, name: "WIND_TOWER"}
        ];

        let activeTabId = 0;
        let isAIEnabled = true;
        let isDrawerOpen = false;
        let isAlertActive = false;

        function initApp() {
            renderTabs();
            startTime();
            fetch('/start_camera');
            setInterval(checkStatus, 1000);
            // Simulate variable CPU load
            setInterval(() => {
                document.getElementById('cpu-load').innerText = Math.floor(Math.random() * 20) + 10 + '%';
            }, 3000);
        }

        function renderTabs() {
            const container = document.getElementById('tab-container');
            container.innerHTML = VIDEO_SOURCES.map(v => `
                <button class="tab-btn ${v.id === activeTabId ? 'active' : ''}" 
                        onclick="switchVideo(${v.id})" 
                        id="tab-${v.id}">${v.name}
                </button>
            `).join('');
        }

        async function switchVideo(id) {
            if(id === activeTabId) return;
            
            // BUG FIX: Clear any active alert UI immediately
            clearActiveAlert();
            
            const loader = document.getElementById('video-loader');
            loader.style.display = 'flex';
            
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.getElementById(`tab-${id}`).classList.add('active');
            
            try {
                const res = await fetch(`/switch_video/${id}`);
                const data = await res.json();
                if(data.status === 'success') activeTabId = id;
            } catch(e) { console.error(e); }
            
            setTimeout(() => {
                loader.style.display = 'none';
            }, 1000);
        }

        function clearActiveAlert() {
            isAlertActive = false;
            const popup = document.getElementById('fire-popup');
            const viewport = document.getElementById('viewport');
            popup.style.display = 'none';
            viewport.classList.remove('alert-active');
        }

        async function toggleAI() {
            try {
                const res = await fetch('/toggle_detection');
                const data = await res.json();
                isAIEnabled = data.enabled;
                const btn = document.getElementById('btn-ai');
                btn.className = `control-btn ${isAIEnabled ? 'ai-on' : 'ai-off'}`;
            } catch(e) { console.error(e); }
        }

        async function checkStatus() {
            try {
                const res = await fetch('/status');
                const data = await res.json();
                if(data.fire_alert && !isAlertActive) triggerAlert();
            } catch(e) { console.error(e); }
        }

        function triggerAlert() {
            if(isAlertActive) return;
            isAlertActive = true;
            const popup = document.getElementById('fire-popup');
            const viewport = document.getElementById('viewport');
            const sourceText = document.getElementById('alert-source');
            
            sourceText.innerText = `SOURCE: ${VIDEO_SOURCES[activeTabId].name}`;
            popup.style.display = 'block';
            viewport.classList.add('alert-active');
            
            // Auto-hide after 15s if not cleared by switch
            setTimeout(() => {
                if(isAlertActive) clearActiveAlert();
            }, 15000);

            if(isDrawerOpen) fetchLogs();
        }

        function toggleDrawer() {
            const drawer = document.getElementById('log-drawer');
            isDrawerOpen = !isDrawerOpen;
            isDrawerOpen ? drawer.classList.add('open') : drawer.classList.remove('open');
            if(isDrawerOpen) fetchLogs();
        }

        async function fetchLogs() {
            const list = document.getElementById('log-list');
            try {
                const res = await fetch('/api/logs');
                const logs = await res.json();
                if(logs.length === 0) {
                    list.innerHTML = `<div class="p-5 text-center text-muted">DATABASE_EMPTY</div>`;
                    return;
                }
                list.innerHTML = logs.map(log => `
                    <div style="background: rgba(255,255,255,0.03); border: 1px solid var(--glass-border); padding: 20px; margin-bottom: 15px; border-left: 4px solid var(--neon-red);">
                        <div class="d-flex justify-content-between mb-2">
                            <span class="text-danger fw-bold">CRITICAL_DETECTION</span>
                            <span class="text-white-50 small">${(log.confidence*100).toFixed(0)}%_CONF</span>
                        </div>
                        <div class="text-primary small mb-1">${log.source}</div>
                        <div class="text-white-50" style="font-size: 0.7rem; font-family: monospace;">TIMESTAMP: ${log.timestamp}</div>
                    </div>
                `).join('');
            } catch(e) { console.error(e); }
        }

        function startTime() {
            setInterval(() => {
                document.getElementById('current-time').innerText = new Date().toLocaleTimeString();
            }, 1000);
        }
    </script>
</body>
</html>
"""

LANDING_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AEGIS | Initialization</title>
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Rajdhani:wght@300;500;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        body {
            background-color: #020617;
            color: #fff;
            margin: 0;
            overflow: hidden;
            font-family: 'Rajdhani', sans-serif;
            display: flex;
            justify-content: center;
            align-items: center;
            height: 100vh;
        }

        .landing-container {
            text-align: center;
            position: relative;
            z-index: 10;
        }

        .hex-bg {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            background-image: 
                radial-gradient(circle at 50% 50%, rgba(0, 242, 255, 0.1) 0%, transparent 70%);
            z-index: 1;
        }

        .scanning-circle {
            width: 300px;
            height: 300px;
            border-radius: 50%;
            border: 2px solid rgba(0, 242, 255, 0.3);
            margin: 0 auto 40px;
            position: relative;
            display: flex;
            justify-content: center;
            align-items: center;
            box-shadow: 0 0 50px rgba(0, 242, 255, 0.2);
        }

        .scanning-circle::after {
            content: '';
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            border-radius: 50%;
            border: 2px solid var(--neon-blue);
            border-top-color: #fff;
            animation: spin 2s linear infinite;
        }

        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }

        .logo-text {
            font-family: 'Orbitron', sans-serif;
            font-size: 3rem;
            font-weight: 700;
            letter-spacing: 10px;
            margin-bottom: 10px;
            color: #fff;
            text-shadow: 0 0 20px rgba(0, 242, 255, 0.8);
        }

        .status-text {
            color: #00f2ff;
            letter-spacing: 5px;
            font-size: 1rem;
            margin-bottom: 40px;
            height: 20px;
        }

        .init-btn {
            background: transparent;
            border: 2px solid #00f2ff;
            color: #00f2ff;
            padding: 15px 40px;
            font-family: 'Orbitron', sans-serif;
            font-size: 1.2rem;
            letter-spacing: 5px;
            cursor: pointer;
            transition: all 0.4s;
            position: relative;
            overflow: hidden;
            clip-path: polygon(10% 0%, 100% 0%, 100% 70%, 90% 100%, 0% 100%, 0% 30%);
        }

        .init-btn:hover {
            background: rgba(0, 242, 255, 0.1);
            box-shadow: 0 0 30px #00f2ff;
            color: #fff;
        }

        /* Surveillance Animation Mockup */
        .scan-line {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 2px;
            background: #00f2ff;
            box-shadow: 0 0 10px #00f2ff;
            animation: scan 4s linear infinite;
        }
        @keyframes scan { 0% { top: 0; } 100% { top: 100%; } }

        .binary-rain {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            pointer-events: none;
            opacity: 0.1;
            font-family: monospace;
            font-size: 12px;
            color: #00f2ff;
            overflow: hidden;
        }
    </style>
</head>
<body>
    <div class="hex-bg"></div>
    <div class="binary-rain" id="binary"></div>
    
    <div class="landing-container">
        <div class="scanning-circle">
            <i class="fas fa-microchip fa-4x" style="color: #00f2ff; text-shadow: 0 0 20px #00f2ff;"></i>
            <div class="scan-line"></div>
        </div>
        <h1 class="logo-text">AEGIS</h1>
        <div class="status-text" id="status">CONNECTING TO NEURAL LINK...</div>
        <button class="init-btn" onclick="initializeSystem()">INITIALIZE_BOOT</button>
    </div>

    <script>
        const statusEl = document.getElementById('status');
        const phrases = [
            "DECRYPTING ENCRYPTED FEED...",
            "CALIBRATING THERMAL SENSORS...",
            "ESTABLISHING SECURE PROTOCOL...",
            "AEGIS SYSTEM ARMED.",
            "READY FOR DEPLOYMENT."
        ];
        let pIdx = 0;
        setInterval(() => {
            statusEl.innerText = phrases[pIdx];
            pIdx = (pIdx + 1) % phrases.length;
        }, 2000);

        function initializeSystem() {
            statusEl.innerText = "INITIALIZING CORE... ACCESS GRANTED.";
            setTimeout(() => {
                window.location.href = '/dashboard';
            }, 800);
        }

        // Fill background with random binary
        const bin = document.getElementById('binary');
        for(let i=0; i<100; i++) {
            const span = document.createElement('span');
            span.style.position = 'absolute';
            span.style.left = Math.random() * 100 + '%';
            span.style.top = Math.random() * 100 + '%';
            span.innerText = Math.random() > 0.5 ? '1' : '0';
            bin.appendChild(span);
        }
    </script>
</body>
</html>
"""
# -------------------------------------------------------------------------
# FLASK ROUTES
# -------------------------------------------------------------------------
@app.route('/')
def landing():
    return render_template_string(LANDING_TEMPLATE)

@app.route('/dashboard')
def dashboard():
    return render_template_string(HTML_TEMPLATE)
@app.route('/video_feed')
def video_feed():
    if not is_running:
        start_camera()
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
@app.route('/start_camera')
def start_camera():
    global camera, is_running, active_video_id
    with lock:
        if not is_running or camera is None:
            source_path = VIDEO_SOURCES[active_video_id]["path"]
            if os.path.exists(source_path):
                if camera is not None:
                    camera.release()
                camera = cv2.VideoCapture(source_path)
                is_running = True
                print(f"Video Source Started: {source_path}")
            else:
                return jsonify(status='error', message=f'File not found: {source_path}')
    return jsonify(status='success')

@app.route('/switch_video/<int:vid>')
def switch_video(vid):
    global camera, is_running, active_video_id, fire_alert_active, fire_log_written
    if vid < 0 or vid >= len(VIDEO_SOURCES):
        return jsonify(status='error', message='Invalid Video ID')
    
    with lock:
        active_video_id = vid
        source_path = VIDEO_SOURCES[vid]["path"]
        if os.path.exists(source_path):
            if camera is not None:
                camera.release()
            camera = cv2.VideoCapture(source_path)
            is_running = True
            fire_alert_active = False # Reset alert for new video
            fire_log_written = False # Reset log trigger
            print(f"Switched to Video: {source_path}")
            return jsonify(status='success', name=VIDEO_SOURCES[vid]["name"])
        else:
            return jsonify(status='error', message=f'File not found: {source_path}')
@app.route('/toggle_detection')
def toggle_detection():
    global detection_enabled
    detection_enabled = not detection_enabled
    print(f"AI Detection Toggled: {detection_enabled}")
    return jsonify({'status': 'success', 'enabled': detection_enabled})
@app.route('/status')
def get_status():
    global fire_alert_active
    return jsonify({'fire_alert': fire_alert_active})
@app.route('/api/logs')
def get_logs():
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r') as f:
                for line in f:
                    if line.strip():
                        logs.append(json.loads(line))
        except:
            pass
    return jsonify(logs[::-1])
# -------------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------------
if __name__ == '__main__':
    print("----------------------------------------------------------------")
    print("SERVER STARTED.")
    print("1. Localhost: http://127.0.0.1:6001")
    print("2. Network IP: http://0.0.0.0:6001 (Use your PC's IP)")
    print("----------------------------------------------------------------")
    # host='0.0.0.0' makes it accessible on the local network
    app.run(host='0.0.0.0', debug=True, port=6001, threaded=True)