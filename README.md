# 🛡️ AI Claim Assessor: Automated Insurance Triage Pipeline

![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

An end-to-end, full-stack AI application that automates vehicle insurance claims. This system replaces manual human appraisal by combining state-of-the-art computer vision (for damage feature extraction) with tabular machine learning (for actuarial fraud detection) to generate a real-time **Claim Approval Probability**.

---

## 📸 System Preview

*(Add your `Final_MaskRCNN_Test.png` screenshot here by dragging and dropping it into the GitHub editor!)*

---

## 🧠 Pipeline Architecture

This system relies on a strictly sequential, multi-model pipeline:

1. **Client Request:** User uploads a vehicle damage image and enters a requested claim amount via the React UI.
2. **Vision Model 1 (The Anatomist):** The image hits the FastAPI backend and is processed by **YOLOv8**, which performs object detection to isolate specific vehicle components (e.g., Bumper, Headlight, Hood).
3. **Vision Model 2 (The Pathologist):** The image is simultaneously processed by **Mask R-CNN**, which performs instance segmentation to generate pixel-perfect color masks over the actual structural damage (dents, shatters, scratches).
4. **Logic Integration:** The backend calculates the overlap between the YOLO component boxes and the Mask R-CNN damage masks to output a structural classification (e.g., "Severe Damage on Front Bumper").
5. **Tabular Inference:** The structural classification and the user's claim amount are dynamically mapped to a **Scikit-Learn Random Forest Classifier** (trained on historic insurance fraud data) to output a strict 0.0 to 1.0 approval probability.

---

## 🛠️ Technology Stack

**Frontend (Client Layer)**
* **Core:** React.js + Vite
* **Styling:** Tailwind CSS (Dark Mode / Glassmorphism UI)
* **Image Handling:** Base64 dynamic rendering

**Backend (Orchestration Layer)**
* **Framework:** FastAPI (Python)
* **Server:** Uvicorn (ASGI)
* **Database:** SQLite3 (Claim logging & auditing)

**Machine Learning (Inference Layer)**
* **Component Detection:** YOLOv8 (PyTorch)
* **Damage Segmentation:** Mask R-CNN (Legacy TensorFlow 2.4 / Keras)
* **Tabular Fraud Model:** Random Forest Classifier (Scikit-Learn, Pandas)
* **Image Processing:** OpenCV (`opencv-python-headless`), Scikit-Image

---

## ⚠️ Important Implementation Constraints

To achieve pixel-level instance segmentation, this project utilizes a custom Mask R-CNN implementation. Because the underlying architecture relies on legacy Keras and TensorFlow 2.4 operations, the backend **must be run in a Python 3.8 environment**. Modern Python (3.10+) will cause fatal pathing conflicts with `h5py` weight loading. 

This repository utilizes a `.gitignore` shield to exclude the heavy portable `python_bin`, `venv`, and `node_modules` directories.

---

## 🚀 Local Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/ayushprasad89P13/ai-damage-claim-assessor.git
cd ai-damage-claim-assessor
```

### 2. Backend Initialization (Strictly Python 3.8)
Ensure you are using Python 3.8 to avoid TensorFlow/Keras conflicts.

```bash
# Create and activate the virtual environment
python3.8 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install strictly pinned ML dependencies
pip install -r server/requirements.txt
```

### 3. Frontend Initialization
```bash
cd client
npm install
```

### 4. Run the Pipeline
Open two separate terminal instances.

**Terminal 1: Start the API Orchestrator**

```bash
cd server
uvicorn main:app --reload --port 8000
```

**Terminal 2: Start the React UI**

```bash
cd client
npm run dev
```
Navigate to http://localhost:5173 in your browser to submit a test claim!
