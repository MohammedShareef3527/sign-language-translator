import cv2
import mediapipe as mp
import pyttsx3

engine = pyttsx3.init()

last_sign = ""
stable_count = 0
current_word = ""

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera could not be opened")
    exit()

print("Camera opened successfully")

def get_finger_states(hand_landmarks):

    tips = [4, 8, 12, 16, 20]
    fingers = []

    fingers.append(
        1 if hand_landmarks.landmark[4].x <
             hand_landmarks.landmark[3].x else 0
    )

    for tip in tips[1:]:
        fingers.append(
            1 if hand_landmarks.landmark[tip].y <
                 hand_landmarks.landmark[tip - 2].y else 0
        )

    return fingers

def recognize_sign(fingers):

    if fingers == [0, 0, 0, 0, 0]:
        return "A"

    elif sum(fingers) >= 4:
        return "B"

    elif fingers[0] == 1 and fingers[1] == 1 and sum(fingers) <= 2:
        return "C"

    return "Unknown"

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    sign = "No Hand"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            fingers = get_finger_states(hand_landmarks)

            sign = recognize_sign(fingers)

            if sign != "Unknown":

                if sign == last_sign:
                    stable_count += 1
                else:
                    stable_count = 1

                if stable_count >= 10:

                    current_word += sign

                    print("Added:", sign)
                    print("Current Word:", current_word)

                    engine.say(sign)
                    engine.runAndWait()

                    stable_count = 0
                    last_sign = ""

                else:
                    last_sign = sign

            else:
                stable_count = 0
                last_sign = ""

    cv2.putText(
        frame,
        f"Sign: {sign}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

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
        "S = Speak Word | C = Clear | ESC = Exit",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("Sign Language Translator", frame)

    key = cv2.waitKey(1) & 0xFF

    # DEBUG
    if key != 255:
        print("KEY PRESSED:", key)

    # Speak whole word
    if key == ord('s'):

        print("S KEY DETECTED")
        print("Current Word =", current_word)

        if current_word:

            engine.say(current_word)
            engine.runAndWait()

            print("WORD SPOKEN")

        else:

            engine.say("No word available")
            engine.runAndWait()

            print("WORD EMPTY")

    # Clear word
    if key == ord('c'):

        current_word = ""

        print("Word Cleared")

    # Exit
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()