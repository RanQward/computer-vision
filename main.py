import cv2
import mediapipe as mp
import subprocess
import time

BROWSER_APP = "Safari"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Камера не найдена")
    hands.close()
    exit()

current_gesture = None
gesture_frames = 0
last_action = None

STABLE_FRAMES = 8

def detect_gesture(hand):
    lm = hand.landmark

    thumb_tip = lm[4].y
    thumb_ip = lm[3].y
    thumb_mcp = lm[2].y

    index_folded = lm[8].y > lm[6].y
    middle_folded = lm[12].y > lm[10].y
    ring_folded = lm[16].y > lm[14].y
    pinky_folded = lm[20].y > lm[18].y

    other_fingers_folded = all([
        index_folded,
        middle_folded,
        ring_folded,
        pinky_folded
    ])

    if not other_fingers_folded:
        return None

    if thumb_tip < thumb_ip < thumb_mcp:
        return "UP"

    if thumb_tip > thumb_ip > thumb_mcp:
        return "DOWN"

    return None

def open_browser():
    print("Открывается браузер...")
    subprocess.Popen(["open", "-a", BROWSER_APP])

def close_browser():
    print("Закрываем браузер...")
    subprocess.run([
        "osascript",
        "-e",
        f'tell application "{BROWSER_APP}" to quit'
    ])

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 30)

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = hands.process(rgb_frame)

    detected_gesture = None

    if result.multi_hand_landmarks:
            
        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            detected_gesture = detect_gesture(hand_landmarks)

    if detected_gesture == current_gesture:
        gesture_frames += 1
    else:
        current_gesture = detected_gesture
        gesture_frames = 1

    if gesture_frames == STABLE_FRAMES:

        if current_gesture == "UP" and last_action != "UP":

            open_browser()
            last_action = "UP"

        elif current_gesture == "DOWN" and last_action != "DOWN":

            close_browser()
            last_action = "DOWN"

    if detect_gesture is None:
        last_action = None

    if current_gesture == "UP":
        text = "THUMB UP - OPEN BROWSER"
        color = (0, 255, 0)

    elif current_gesture == "DOWN":
        text = "THUMB DOWN = CLOSE BROWSER"
        color = (0, 0, 255)
        
    else:
        text = "SHOW YOUR GESTURE"
        color = (255, 255, 255)

    cv2.putText(
        frame, 
        text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.imshow("AI Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()

