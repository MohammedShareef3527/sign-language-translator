import cv2
import mediapipe as mp
import joblib
import pyttsx3

# =========================
# Load Model
# =========================
model = joblib.load("model.pkl")

# =========================
# Text To Speech
# =========================
engine = pyttsx3.init()

# =========================
# Variables
# =========================
current_word = ""
last_prediction = ""
prediction_count = 0

# =========================
# MediaPipe Setup
# =========================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =========================
# Camera
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera could not be opened")
    exit()

print("Translator Started")

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    predicted_letter = ""

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = []

            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            prediction = model.predict([landmarks])[0]

            predicted_letter = prediction

            # Stability check
            if prediction == last_prediction:
                prediction_count += 1
            else:
                prediction_count = 0

            if prediction_count > 15:

                current_word += prediction

                print("Added:", prediction)
                print("Word:", current_word)

                engine.say(prediction)
                engine.runAndWait()

                prediction_count = 0

            last_prediction = prediction

    else:
        last_prediction = ""
        prediction_count = 0

    # Display prediction
    cv2.putText(
        frame,
        f"Letter: {predicted_letter}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display word
    cv2.putText(
        frame,
        f"Word: {current_word}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        "S = Speak Word | C = Clear",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("AI Sign Language Translator", frame)

    key = cv2.waitKey(1) & 0xFF

    # Speak word
    if key == ord('s'):

        if current_word:

            engine.say(current_word)
            engine.runAndWait()

    # Clear word
    if key == ord('c'):

        current_word = ""

        engine.say("Word Cleared")
        engine.runAndWait()

    # Exit
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()