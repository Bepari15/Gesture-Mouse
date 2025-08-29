import cv2
import mediapipe as mp
import pyautogui
import math

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils


screen_width, screen_height = pyautogui.size()


cap = cv2.VideoCapture(0)
cam_width, cam_height = 640, 480
cap.set(3, cam_width)
cap.set(4, cam_height)

click_down = False  

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                x, y = int(lm.x * cam_width), int(lm.y * cam_height)
                lm_list.append((x, y))

    
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Index finger tip (landmark 8) and thumb tip (landmark 4)
            index_x, index_y = lm_list[8]
            thumb_x, thumb_y = lm_list[4]

            # Move mouse to index finger location (mapped to screen)
            screen_x = int(screen_width * index_x / cam_width)
            screen_y = int(screen_height * index_y / cam_height)
            pyautogui.moveTo(screen_x, screen_y)

           
            cv2.circle(frame, (index_x, index_y), 10, (255, 0, 255), cv2.FILLED)

            # Click if thumb and index are close
            distance = math.hypot(thumb_x - index_x, thumb_y - index_y)
            if distance < 30:
                cv2.circle(frame, (index_x, index_y), 15, (0, 255, 0), cv2.FILLED)
                if not click_down:
                    pyautogui.click()
                    click_down = True
            else:
                click_down = False

    cv2.imshow("Gesture-Controlled Mouse", frame)

    # Exit on ESC key
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
