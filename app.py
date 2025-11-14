import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

# Load your gesture model (SavedModel format)
model = tf.keras.models.load_model("mp_hand_gesture", compile=False)

# Load gesture names
with open("gesture.names", "r") as f:
    classNames = f.read().split("\n")

# Mediapipe setup
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    className = ""

    if result.multi_hand_landmarks:
        landmarks = []

        for handLms in result.multi_hand_landmarks:
            for lm in handLms.landmark:
                landmarks.append([lm.x * w, lm.y * h])

            mpDraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS)

        # Convert to model friendly format
        input_array = np.array([landmarks], dtype=np.float32)

        # Predict gesture class
        prediction = model.predict(input_array)[0]
        className = classNames[np.argmax(prediction)]

    # Display result
    cv2.putText(frame, className, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255), 2)

    cv2.imshow("Hand Gesture Detection", frame)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
