import cv2
import mediapipe as mp
import csv
import os

# Letter you are collecting
LETTER = "A"

# Create dataset folder
os.makedirs("dataset", exist_ok=True)

csv_file = f"dataset/{LETTER}.csv"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

sample_count = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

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

            cv2.putText(
                frame,
                f"Samples: {sample_count}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            key = cv2.waitKey(1)

            if key == ord('s'):

                with open(csv_file, "a", newline="") as f:
                    writer = csv.writer(f)

                    writer.writerow(landmarks)

                sample_count += 1

                print("Saved", sample_count)

    cv2.imshow(f"Collecting {LETTER}", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()