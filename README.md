# Hand Gesture Recognition

This project is a **real-time hand gesture recognition system** built using **MediaPipe**, **OpenCV**, and **TensorFlow**. It supports both **direct webcam detection** and a **Flask-based web interface** to display live predictions.

The model (`mp_hand_gesture`) is a **TensorFlow SavedModel** and can recognize a range of hand gestures defined in `gesture.names`.

---

## Project Structure

hand_gesture_recognition/
│
├── app.py # Flask web app
├── hand_gesture_detection.py # Standalone real-time detection
├── gesture.names # List of gestures (one per line)
├── mp_hand_gesture/ # TensorFlow SavedModel folder
│ ├── assets/
│ ├── variables/
│ └── saved_model.pb
├── static/
│ └── favicon.ico
└── templates/
├── index.html
└── start_detection.html## Requirements

- Python **3.10** (recommended) — **MediaPipe is not compatible with Python 3.11+**
- TensorFlow 2.15+  
- OpenCV  
- MediaPipe  
- Flask  
- Numpy  

### Install dependencies:

```bash
pip install tensorflow==2.15.0
pip install opencv-python
pip install mediapipe==0.10.8
pip install flask
pip install numpy
python hand_gesture_detection.py

python app.py
Troubleshooting

MediaPipe installation issues: Only compatible with Python 3.7–3.10 on Windows. If using Python 3.11+, use mediapipe-r (unofficial).

TensorFlow SavedModel errors: The project uses pure TensorFlow to load the model, avoiding Keras 3 .h5 restrictions.

FPS is low: Ensure no other heavy applications are using the CPU/GPU.
