# 🎓 AI Exam Proctoring System

A real-time AI-powered exam proctoring tool that uses your webcam to detect cheating behaviors like looking away, phone usage, and multiple people in frame.

---

## 📦 What's Included

```
Intelligent_Exam_Proctoring/
├── proctoring.py        ← Main Python proctoring script (backend API server)
├── mock_test.html       ← HTML5 Mock Test app (frontend)
├── START_EXAM.bat       ← Interactive Windows launcher (runs HTML + Python)
├── SETUP.bat            ← One-click dependency installer
├── yolov8n.pt           ← YOLOv8 AI model (phone/object detection)
├── README.md            ← This documentation file
└── violations/          ← Auto-created folder for snapshot evidence
```

---

## ✅ Requirements

- **Windows 10/11** (64-bit)
- **Python 3.12** (Important: MediaPipe currently requires Python 3.12, so please download 3.12.x specifically)
- A working **webcam**
- A modern web browser (Chrome, Edge, Firefox, or Safari)

---

## 🚀 One-Click Setup & Run

### Step 1 — Install Python 3.12
1. Download Python 3.12 from: https://www.python.org/downloads/release/python-3129/
2. Run the installer.
3. ⚠️ **CRITICAL:** Make sure to check **"Add Python to PATH"** at the bottom of the install screen before proceeding.

### Step 2 — Set Up the Virtual Environment
1. Double-click **`SETUP.bat`** in the project folder.
2. It will automatically check for Python 3.12, create a virtual environment (`venv`), and install all necessary AI/CV dependencies (`opencv-python`, `mediapipe`, `ultralytics`, `pandas`, `numpy`).

### Step 3 — Start the Exam
1. Double-click **`START_EXAM.bat`**.
2. Type in the **Student Name** and **Exam Name** when prompted.
3. The launcher will automatically:
   - Open **`mock_test.html`** in your default web browser.
   - Start the **AI Proctoring webcam feed** in a separate window.

---

## 🛑 How the Exam Ends
When you finish answering the questions in the browser and click **Submit Exam**:
1. The webpage will automatically send a shutdown signal to the Python proctoring server.
2. The webcam proctoring window will close instantly.
3. The results page in the browser will dynamically render a **Suspicious Activity Report** showing:
   - A list of all flagged violations (e.g. cell phone detected, looking down, etc.) with timestamps.
   - Your final proctoring risk score (Low, Medium, High, or Critical).
   - Your attention rating percentage throughout the exam.
4. A csv report is saved locally as **`Proctoring_Report.csv`**.

---

## 📊 What It Detects

| Detection | What triggers it |
|---|---|
| 👀 Looking Left / Right | Eyes move too far to the side |
| 🔄 Head Tilted | Head is noticeably tilted |
| 🙈 Face Not Visible | No face seen for 3+ seconds |
| 👥 Multiple Persons | More than 1 person in frame |
| 📱 Cell Phone | Phone visible in webcam |

Each violation adds to a **Suspicion Score**, which shows as:
- 🟢 LOW (0–50)
- 🟡 MEDIUM (50–100)
- 🔴 HIGH (100–150)
- 🚨 CRITICAL (150+)

---

## 📁 Output Files

| File | Description |
|---|---|
| `Proctoring_Report.csv` | Full log of all events with timestamps |
| `violations/evidence_*.jpg` | Snapshots saved when serious violations occur |

---

## ❓ Common Issues

| Problem | Fix |
|---|---|
| `py -3.12` not found | Make sure Python 3.12 is installed and added to PATH |
| `No module named mediapipe` | Make sure you activated `venv` before running pip install |
| Webcam not opening | Check if another app is using your webcam (Zoom, Teams, etc.) |
| Script opens and closes instantly | Your webcam may not be accessible — try restarting your PC |

---

## 💡 Tips

- Run the script in a **well-lit room** for better face detection
- Make sure your **face is clearly visible** in the webcam when starting
- The script uses cooldowns (3 seconds) to avoid repeated alerts for the same action
