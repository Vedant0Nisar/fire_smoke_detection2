# CERTIFICATE

This is to certify that the project report entitled **"Real-Time Fire and Smoke Detection System using Deep Learning"** submitted by **[Your Name/Team Names]** in partial fulfillment of the requirements for the award of the degree of **[Your Degree, e.g., Bachelor of Technology]** in **[Your Department]**, is a bona fide record of the project work carried out by them under my supervision and guidance. The results embodied in this thesis have not been submitted to any other University or Institution for the award of any degree or diploma.

<br><br><br>
**Signature of Supervisor**  
[Name of Supervisor]  
[Designation]  

---
<br>

# DECLARATION

I/We hereby declare that the project work entitled **"Real-Time Fire and Smoke Detection System using Deep Learning"** is an authentic record of our own work carried out at **[Institute/University Name]** under the guidance of **[Guide's Name]**. The matter embodied in this thesis has not been submitted by us for the award of any other degree or diploma to any other university or institute. All the resources, datasets, and frameworks utilized in the culmination of this project have been duly acknowledged.

<br><br><br>
**Date:** [Date]  
**Signature of Student(s)**  
[Your Name(s)]  

---
<br>

# CERTIFICATE BY EXAMINERS

This is to certify that the project work entitled **"Real-Time Fire and Smoke Detection System using Deep Learning"** submitted by **[Your Name/Team Names]** has been examined by us and is approved for the award of the degree. We commend the integration of a custom deep learning model into a functional, real-time web surveillance application.

<br><br><br>
**Internal Examiner:** _______________  
**External Examiner:** _______________  
**Date:** [Date]  

---
<br>

# ACKNOWLEDGEMENT

I/We would like to express our profound gratitude to our project guide, **[Guide's Name]**, for their invaluable support, critical insights, and continuous supervision throughout the course of this project. We also extend our sincere thanks to the Head of the Department, **[HOD's Name]**, and the institution for providing the necessary facilities and computational resources to train the models. Finally, we thank our family and friends for their constant motivation, patience, and support which drove this endeavor to a successful conclusion.

---
<br>

# ABSTRACT

The devastating impact of urban, industrial, and wildland fires has necessitated the evolution of rapid-response anomaly detection mechanisms. Traditional fire detection systems primarily rely on physical sensors—such as thermal, particulate, and chemical smoke detectors. Unfortunately, these mechanisms are intrinsically constrained; they require the hazard to physically reach the sensor, resulting in critical delays, and are largely ineffective in sprawling outdoor environments. 

To overcome these structural limitations, this thesis details the research, development, and deployment of a highly responsive visual surveillance system utilizing state-of-the-art computer vision. Engineered around the **YOLOv8** (You Only Look Once) deep neural network architecture, the core model was specifically trained using a diverse, annotated "Fire and Smoke" dataset sourced from **Roboflow**. This allowed the model to rapidly distinguish distinct thermal anomalies across varying environmental contexts.

Furthermore, the intelligence of this model was deeply integrated into a robust, multi-threaded backend server built on **Python Flask** and **OpenCV**, christened as the **AEGIS Neural Command Dashboard**. The web-based system efficiently handles live byte-streaming from multiple distinct camera feeds (including factory, jungle, and electrical transformer viewpoints). Features such as hardware-accelerated inferencing (via CUDA), autonomous critical alert triggering, and persistent JavaScript Object Notation (JSONL) event logging ensure a comprehensive, real-time security overview. The application successfully demonstrates how deeply integrating scalable AI models directly into immersive surveillance user interfaces can exponentially decrease response latency.

---
<br>

# LIST OF FIGURES

*Figure 1: Complete System Hardware and Software Flowchart*  
*Figure 2: Project File System and Source Code Organization*  
*Figure 3: AEGIS Initialization Web-Terminal and Connection Screen*  
*Figure 4: Main Surveillance UI featuring the Multi-feed Tab Selector*  
*Figure 5: Detection Action: YOLOv8 Bounding Boxes actively identifying flames*  
*Figure 6: Critical Overload UI: Red-alert borders and thermal anomaly warnings invoked*  
*Figure 7: Incident Logging Drawer parsing the backend `fire_log.jsonl` database*  

*(Note: Please insert the respective page numbers in the final Word document here)*

---
<br>

# LIST OF ABBREVIATIONS

- **AI**: Artificial Intelligence
- **CNN**: Convolutional Neural Network
- **UI/UX**: User Interface / User Experience
- **YOLO**: You Only Look Once
- **FPS**: Frames Per Second
- **JSONL**: JavaScript Object Notation Lines
- **CUDA**: Compute Unified Device Architecture (NVIDIA)
- **HTTP**: Hypertext Transfer Protocol
- **RTSP**: Real-Time Streaming Protocol
- **DOM**: Document Object Model

---
<br>

# CHAPTER 1: INTRODUCTION

## 1.1 Overview
In the contemporary era of rapid industrialization and unpredictable climate shifts, the frequency of uncontrolled fires—ranging from electrical transformer malfunctions to uncontrollable forest wildfires—has seen an alarming global increase. Historically, securing infrastructure against these hazards relies on proximity-based alarm networks. However, modern surveillance cameras are omnipresent. By equipping these existing optical networks with Artificial Intelligence, specifically deep learning methodologies, we can transform standard cameras into proactive, algorithmic smart-sensors.

## 1.2 Problem Statement
The inherent flaw in optical smoke detectors or localized thermal sensors is the dependency on saturation; for the alarm to trigger, smoke must fill the room, or ambient heat must severely spike. In outdoor settings, such as windmill farms or dense forestry, these traditional sensors are rendered completely obsolete. The challenge lies in developing an autonomous algorithmic software capable of visually verifying the existence of fire or smoke on a pixel level, without relying on human monitors who are susceptible to fatigue.

## 1.3 Project Goal
The primary objective of this project is to develop and deploy an intelligent, localized surveillance web-application. This software must take in multiple continuous video feeds, process every single frame using an advanced machine learning backend, dynamically overlay bounding boxes to isolate the hazard, and instantly report the findings strictly through an encrypted and stylized user dashboard.

## 1.4 Impact, Significant and Contribution
This project contributes a full-stack, end-to-end framework. It begins with the fundamental data curation utilizing Roboflow, shifts to deep neural network training procedures, and culminates in a production-ready User Interface (the AEGIS dashboard). By providing real-time visual alerts and storing analytical logs, the system drastically cuts down emergency response times. It provides authorities an immediate visual context of the fire, allowing them to gauge severity before arriving on-site.

---
<br>

# CHAPTER 2: LITERATURE SURVEY

Over the last decade, visual fire detection algorithms have undergone a massive paradigm shift. 
In the early 2010s, researchers utilized handcrafted feature extraction. Algorithms were written to detect specific RGB or HSV color thresholds matching "fire orange/red" or to monitor rapid pixel motion to simulate flickering. These primitive mechanisms were notoriously brittle, often triggering false alarms when pointed at setting suns, red vehicles, or flickering neon signs.

The introduction of Convolutional Neural Networks (CNNs) eliminated the need for human-engineered features. Architectures such as SSD (Single Shot MultiBox Detector) and R-CNN (Region-based CNN) offered excellent accuracy but demanded incredibly heavy computational power, restricting them from operating smoothly at adequate Frames Per Second (FPS) on live video.

The transition to the **YOLO (You Only Look Once)** architecture stabilized the industry standard. YOLO analyzes an entire image during a singular forward propagation pass, drastically reducing processing latency. For this project, **Ultralytics YOLOv8** was selected due to its highly optimized anchor-free detection mechanism, seamless integration with PyTorch (`torch.cuda` acceleration), and its unique proficiency in detecting amorphous, non-rigid objects like smoke and fire which inherently lack fixed geometric boundaries.

---
<br>

# CHAPTER 3: AIM & OBJECTIVES

## 3.1 Aim
To engineer a complete ecosystem that integrates a custom-trained deep learning inference model into a highly interactive, responsive, and robust surveillance web server. 

## 3.2 Objectives
1. **Targeted Dataset Curation**: Acquire a varied dataset encompassing instances of fire and smoke under multiple lighting and environmental conditions utilizing the Roboflow platform to ensure high model variance.
2. **Model Training via Transfer Learning**: Train an Ultralytics YOLOv8 model using pre-trained `yolov8n.pt` weights to rapidly converge on dual-class identification (Fire and Smoke).
3. **Multi-Threaded Backend Construction**: Develop a Python-based Flask backend leveraging OpenCV to handle continuous live video buffers securely without hanging the server thread.
4. **Immersive Dashboard Design**: Code the "AEGIS Neural Command" dashboard utilizing modern web standards (Bootstrap, FontAwesome, Orbitron fonts) featuring a glassmorphism style, ensuring it handles real-time AJAX requests for logging and alerts seamlessly.
5. **System Logging & Persistence**: Incorporate a localized JSONL (JSON Lines) tracking system to save timestamps, source names, and AI confidence percentages whenever an anomaly surfaces.

## 3.3 Challenges
- **Video Buffer Latency**: Reading frames via OpenCV and pushing them across standard HTTP byte boundary streams (`multipart/x-mixed-replace`) can cause RAM leaks. Thread locking mechanisms had to be meticulously applied.
- **Hardware Bottlenecks**: Deep learning inference is a heavy sequential process. Code had to be programmed to dynamically assess whether the host system possessed a CUDA-capable GPU (`torch.cuda.is_available()`), pivoting to the CPU dynamically if unavailable.
- **Asynchronous Front-End Handling**: To prevent the webpage from refreshing, system status and detection states had to be polled asynchronously using JavaScript `fetch` APIs operating on a synchronized looping interval.

---
<br>

# CHAPTER 4: PROPOSED METHODOLOGY

## 4.1 Development Methodology & Procedure
The realization of the AEGIS Surveillance software was orchestrated through a multi-tiered pipeline:

1. **Phase 1: Dataset Formatting with Roboflow:** 
   In deep learning, the model is only as intelligent as the data provided. We migrated to the Roboflow computer vision platform to find exhaustive datasets containing images of active fires, urban plumes of smoke, and indoor incidents. The data was meticulously labeled, placing exact bounding box coordinates `(x, y, w, h)` around the anomalies. Through Roboflow, the dataset was augmented (applying strategic blurs, noise, and brightness adjustments) to simulate poor CCTV quality and exported strictly in YOLO configuration formats.
   
2. **Phase 2: Training the Neural Network:**
   The exported dataset was routed into a Python training loop utilizing the `ultralytics` package. Because training a model from absolute zero requires millions of images, we utilized **Transfer Learning**. We initialized the process with YOLOv8-Nano weights (`yolov8n.pt`), which inherently understands geometric shapes and edges, and re-trained its final neural layers specifically on our Roboflow Fire/Smoke datasets. The resulting output weights (`model/best.pt`) contained the optimal intelligence required for our task.

3. **Phase 3: Video Streaming Engine:**
   OpenCV (`cv2.VideoCapture`) was programmed to digest multiple pre-recorded MP4 clips mapped to distinct scenarios (e.g., *Jungle Cam, Battery Cam, Windmill Cam*). A generator function (`generate_frames()`) continuously loops to snap a frame, pass it into the loaded `best.pt` model, and mathematically draw bounding boxes onto the frame before yielding it down the Flask pipeline. 

4. **Phase 4: User Interface Engineering:**
   Rather than a basic terminal window, an immersive, professional, and military-styled user interface was programmed entirely from scratch utilizing HTML, integrated CSS styling, and Vanilla JavaScript to visualize the backend activity. 

---
<br>

# CHAPTER 5: DESIGN & IMPLEMENTATION

## 5.1 System Architecture Flow
The workflow of the active application operates cyclically:
1. When launched, Flask spins up the local server, and the user interfaces with the Landing Page.
2. Upon hitting the 'Initialize System' button, the DOM transitions to the main AEGIS Dashboard.
3. The JavaScript actively polls the `/status` endpoint on the server every `1000ms`. 
4. Meanwhile, the Python backend locks the active video thread (`threading.Lock()`), intercepts a frame via OpenCV, and passes it to the `model.predict()` function using a confidence threshold of **0.22**.
5. If the AI detects a `class_name` containing "fire" or "smoke", the backend flags the `fire_alert_active` variable and appends a structured record to `fire_log.jsonl`.
6. During the immediate next browser poll, the JavaScript intercepts this alert, dynamically forcing the screen into a pulsating red-alert mode and revealing the notification pop-up.

## 5.2 System Implementation & Key Features
The software suite, housed primarily within `app.py`, showcases numerous advanced integrations:
- **Resilient Model Fallback**: During initialization, the program intelligently wraps the model loader in a `try-except` block. If the local `best.pt` file is missing or corrupted, it automatically retrieves the standard `yolov8n.pt` off the web to prevent a system crash.
- **Dynamic Camera Switching**: Users can actively click between 'Fire Cam', 'Transformer', and 'Jungle Surv' tabs. The JavaScript cleanly wipes all active warnings and intercepts the new video buffer smoothly.
- **Persistent Incident Database**: The inclusion of a slide-out right drawer ("INCIDENT_DB") that asynchronously fetches data from the flat-file database (`fire_log.jsonl`). It renders the exact timestamp, the originating camera source, and the exact AI confidence percentage to construct a permanent security footprint.
- **Visual Effects**: A custom 'Scanline effect', interactive control buttons, and geometric HTML properties simulate a real-world enterprise-grade security nexus.

> **[INSERT FIGURE 1 HERE: Provide an image of your Project Folder Structure. E.g. showing app.py, model folder, videos folder, dataset folder]**

## 5.3 Hardware & Software Prerequisites

### 5.3.1 Hardware Limits
- **Processor Capability**: Minimum Intel Core i5 or Ryzen equivalent to manage OpenCV encodings.
- **System Memory**: 8 GB minimum; 16 GB required for high-resolution video caching.
- **Graphical Compute units (GPU)**: A dedicated NVIDIA GPU (such as RTX 3050 or above) holding up-to-date CUDA toolkits is highly recommended. Utilizing the CPU drastically lowers the FPS output.

### 5.3.2 Software Environment
- **Environment**: Python 3.9+ Virtual Environment (`venv` implementation advised).
- **Deep Learning Backends**: `torch`, `torchvision`, `ultralytics` libraries.
- **Web & Visual Dependencies**: `flask`, `opencv-python (cv2)`.

## 5.5 Core Code Functionality Outline
A vital piece of the architecture revolves around the targeted inference and logging sequence. The logic explicitly filters for precise class anomalies before escalating the alarm:

```python
# AI INFERENCE BLOCK
if detection_enabled:
    results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False, device=DEVICE)
    frame_has_fire = False
    
    # Analyze all generated bounding boxes
    for box in results[0].boxes:
        class_name = model.names[int(box.cls[0])].lower()
        if "fire" in class_name or "smoke" in class_name:
            frame_has_fire = True
            
    # Trigger logging if hazard confirmed
    if frame_has_fire:
        log_fire_event(highest_conf)
        fire_alert_active = True
        
    final_image = results[0].plot()  # Physically draw bounding boxes
```

> **[INSERT FIGURE 2 HERE: Provide a screenshot of the AEGIS Initialization/Landing webpage]**  
> **[INSERT FIGURE 3 HERE: Provide a screenshot of the Main Dashboard UI operating normally on a Jungle or Windmill video feed]**  
> **[INSERT FIGURE 4 HERE: Provide a screenshot of the UI reacting to Fire (Pulsating Red Boundary and the Thermal Anomaly Pop-up)]**  
> **[INSERT FIGURE 5 HERE: Provide a screenshot of the open INCIDENT_DB logging drawer]**  

---
<br>

# CHAPTER 6: RESULT AND DISCUSSION

## 6.1 Results
When undergoing active testing, the custom trained model, interfaced through the Flask web socket, operated flawlessly. The AI easily differentiated background elements (sunlight glares, red metal on industrial equipment) from actual thermal anomalies. The system processed local `.mp4` payloads (representing a windmill, a battery matrix, and an electrical transformer) effectively. Bounding boxes remained tightly grouped on the anomalies using the `0.22` baseline confidence threshold, validating the quality of the Roboflow dataset utilized during training.

The frontend successfully reflected real-time backend updates with nearly zero perceptual latency. Features like the 'Toggle Alert System' (disabling AI scanning on demand) and dynamic incident fetching functioned without stalling the master browser `DOM`.

## 6.2 Discussion
The integration of a YOLO architecture combined with lightweight web technologies proves that high-end AI inference does not require massive mainframes or strictly local C++ desktop applications. Serving OpenCV bytestreams wrapped inside standard HTTP `Content-Type: image/jpeg` boundaries proved to be an exceptionally viable method for streaming live analytics to remote terminals, allowing a security guard to monitor multiple high-risk industrial parameters natively off a standard web browser. 

---
<br>

# CHAPTER 7: APPLICATION

The practical implementation of this mechanism holds numerous real-world applications:
- **Power Grid Monitoring**: As simulated by the `Transformer.mp4` testing set, electrical substations prone to sudden short-circuits and explosive anomalies can be actively monitored to prevent vast blackout radiuses.
- **Renewable Energy Infrastructure**: Surveillance of standalone structures like windmills (`windmill.mp4`) that are highly susceptible to mechanical friction fires and are severely isolated from prompt human intervention.
- **Smart Factory & Chemical Plants**: Environments holding high-risk volatile chemicals or massive battery storage bays (`battery.mp4`) require visual warning systems, as standard smoke sensors corrode or are too high up on warehouse ceilings to detect grounded chemical burns efficiently.

---
<br>

# CHAPTER 8: CONCLUSION

The scope of integrating modern Deep Learning architectures directly into surveillance infrastructure represents a massive leap forward in catastrophe prevention. In this project, a highly sophisticated application was successfully researched, designed, and constructed from end to end. The project proved successful in acquiring robust multi-context fire and smoke datasets via Roboflow, executing hardware-accelerated local AI training utilizing YOLOv8 and PyTorch, and synthesizing those complex operations behind a beautifully engineered, responsive web dashboard built natively in Python and JavaScript. The system effectively mitigates the fundamental flaws of legacy alarms, showcasing that machine vision is capable of delivering prompt, accurate, and localized thermal anomaly alerts.

---
<br>

# CHAPTER 9: FUTURE SCOPE

Although the current system excels at its primary objective of detecting anomalies across localized video payloads, the modular architecture permits significant future scaling:
1. **RTSP Network Ingestion**: Reconfiguring the OpenCV payload reader (`cv2.VideoCapture`) to ingest live RTSP (Real-Time Streaming Protocol) URLs, directly linking the dashboard to live IP security cameras operating globally.
2. **Automated Sub-System Triggering**: Evolving the Python event logger to dispatch Webhooks, SMS alerts (via Twilio), or interface directly with microcontroller-based fire extinguishing deployments upon receiving a flagged alert.
3. **Database Migration**: Transitioning the localized `fire_log.jsonl` architecture onto a dedicated cloud relational database (such as PostgreSQL) or a NoSQL matrix (like MongoDB) for multi-year retention and graphical data analytics.
4. **Edge Hardware Porting**: Porting the completed YOLOv8 `.pt` file format into an edge-accelerated mapping (such as TensorRT) and deploying it directly into the memory banks of edge devices like NVIDIA Jetson Nanos.

---
<br>

# CHAPTER 10: REFERENCE

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). "You Only Look Once: Unified, Real-Time Object Detection." *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
2. Jocher, G., Chaurasia, A., & Qiu, J. (2023). "Ultralytics YOLOv8 Documentation and Open-Source Repositories". Ultralytics. 
3. *Roboflow*, Data Curation, Augmentation, and Annotation Toolset: [https://roboflow.com](https://roboflow.com)
4. *OpenCV* (Open Source Computer Vision Library) Core Documentation: [https://opencv.org/](https://opencv.org/)
5. *Flask Web Development Framework* PyPi Documentation: [https://flask.palletsprojects.com/](https://flask.palletsprojects.com/)

---
<br>

# CHAPTER 11: PUBLICATION

*(Optionally attach any research journal publications, conference proceedings, or college symposium proofs where this mechanism was presented. If none at the moment, leave blank or remove this section out).*
