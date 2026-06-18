# VisionGuard

## AI Retail Theft Detection System

---

## Project Structure

```
VisionGuard/
├── edge_camera.py
├── visionguard_alerts.py
├── global_cloud_server.py
├── security_logs.txt
├── global_enterprise_database.txt
├── yolov8n.pt
├── yolov8n-pose.pt
└── README.md
```

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/VisionGuard.git
cd VisionGuard
```

### 2. Create virtual environment
```bash
python -m venv venv
```

### 3. Activate environment

**Windows**
```bash
venv\Scripts\activate
```

**Linux / Mac**
```bash
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the system

**Start cloud server**
```bash
python global_cloud_server.py
```

**Start edge camera**
```bash
python edge_camera.py
```

**Run alert system**
```bash
python visionguard_alerts.py
```
---

## Features

Real-time object detection and tracking using YOLOv8.  
Suspicious behavior detection like concealment and item disappearance.  
Automated risk scoring and instant alert generation.  
Centralized cloud dashboard for monitoring multiple stores.  

---

## System Workflow

CCTV video is captured and processed through the edge AI module in real time.  
YOLOv8 detects and tracks people and objects in each frame.  
Behavior analysis engine monitors interactions and detects suspicious actions.  
A risk score is generated and alerts are sent to the cloud dashboard.  