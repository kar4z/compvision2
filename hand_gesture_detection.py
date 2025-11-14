import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import time

# --- CONFIG ---
MODEL_PATH = "mp_hand_gesture"
GESTURE_NAMES_FILE = "gesture.names"
WINDOW_NAME = "Hand Gesture Detection"
FRAME_RATE = 30
SMOOTHING_WINDOW = 5

# --- Initialize MediaPipe Hands ---
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mpDraw = mp.solutions.drawing_utils

# --- Load Model using tf.saved_model.load (for SavedModel with optimizer state) ---
try:
    # Load the SavedModel
    loaded_model = tf.saved_model.load(MODEL_PATH)

    # Get the inference function (usually 'serving_default')
    model = loaded_model.signatures['serving_default']

    print(f"[INFO] Model loaded successfully from '{MODEL_PATH}' using tf.saved_model.load()")

    # Optional: Print model signature for debugging
    print(f"[DEBUG] Model signature keys: {list(loaded_model.signatures.keys())}")

except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    exit(1)

# --- Load Gesture Names ---
try:
    with open(GESTURE_NAMES_FILE, "r") as f:
        classNames = [line.strip() for line in f.readlines() if line.strip()]
    print(f"[INFO] Loaded {len(classNames)} gesture names: {classNames}")
except Exception as e:
    print(f"[ERROR] Failed to load gesture names: {e}")
    exit(1)

# --- Initialize Video Capture ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Could not open webcam.")
    exit(1)

# --- Initialize smoothing buffer ---
prediction_buffer = []
last_gesture = ""
last_confidence = 0.0

# --- Main Loop ---
prev_time = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARNING] Failed to capture frame. Exiting...")
        break

    frame_count += 1
    h, w, c = frame.shape
    frame = cv2.flip(frame, 1)  # Mirror image
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hand landmarks
    result = hands.process(rgb)
    className = ""
    confidence = 0.0

    if result.multi_hand_landmarks:
        landmarks = []
        for lmset in result.multi_hand_landmarks:
            for lm in lmset.landmark:
                landmarks.append([lm.x * w, lm.y * h])
            mpDraw.draw_landmarks(frame, lmset, mpHands.HAND_CONNECTIONS)

        # Prepare input for model (reshape to match expected input shape)
        input_array = np.array([landmarks], dtype=np.float32)

        try:
            # Predict using the loaded model signature
            # Note: input tensor name might vary; use 'input_1' or 'inputs' based on your model
            prediction = model(tf.constant(input_array))

            # Extract prediction (output key might vary; common names: 'output_0', 'predictions', etc.)
            # Print prediction keys to debug if needed:
            # print(f"[DEBUG] Prediction keys: {list(prediction.keys())}")

            # Common output key names:
            output_key = None
            for key in prediction.keys():
                if 'output' in key.lower() or 'prediction' in key.lower():
                    output_key = key
                    break

            if output_key is None:
                # Default to first available key if no 'output' found
                output_key = list(prediction.keys())[0]

            prediction_values = prediction[output_key].numpy()[0]
            predicted_class = np.argmax(prediction_values)
            confidence = float(prediction_values[predicted_class])

            # Apply smoothing
            prediction_buffer.append(predicted_class)
            if len(prediction_buffer) > SMOOTHING_WINDOW:
                prediction_buffer.pop(0)

            if len(prediction_buffer) > 0:
                smoothed_class = int(np.bincount(prediction_buffer).argmax())
                className = classNames[smoothed_class]
                last_gesture = className
                last_confidence = confidence

        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")

    # Display results
    cv2.putText(frame, f"Gesture: {className}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()

print(f"\n[INFO] Processed {frame_count} frames.")
if last_gesture:
    print(f"[INFO] Last recognized gesture: '{last_gesture}' with confidence {last_confidence:.2f}")