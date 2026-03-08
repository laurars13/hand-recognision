import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def distance(a, b):
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2)
def is_ok(hand_landmarks):
    landmarks = hand_landmarks.landmark
    thumb_index_close = distance(landmarks[4], landmarks[8]) < 0.08

    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y

    return thumb_index_close and middle_up and ring_up and pinky_up

def hands_heart(left, right):
    index_tips_close = distance(left.landmark[8], right.landmark[8]) < 0.05
    thumb_tips_close = distance(left.landmark[4], right.landmark[4]) < 0.05
    return index_tips_close and thumb_tips_close

def is_fist(hand_landmarks, handedness):
    landmarks = hand_landmarks.landmark

    index_curled  = landmarks[8].y  > landmarks[6].y
    middle_curled = landmarks[12].y > landmarks[10].y
    ring_curled   = landmarks[16].y > landmarks[14].y
    pinky_curled  = landmarks[20].y > landmarks[18].y

    if handedness == "Right":
        thumb_curled = landmarks[4].x > landmarks[3].x
    else:
        thumb_curled = landmarks[4].x < landmarks[3].x

    return index_curled and middle_curled and ring_curled and pinky_curled and thumb_curled


def both_fists(left_landmarks, right_landmarks):
    if left_landmarks is None or right_landmarks is None:
        return False
    return is_fist(left_landmarks, "Left") and is_fist(right_landmarks, "Right")

def is_rock(hand_landmarks, handedness):
    landmarks = hand_landmarks.landmark

    index_up = landmarks[8].y < landmarks[6].y
    pinky_up = landmarks[20].y < landmarks[18].y

    middle_curled = landmarks[12].y > landmarks[10].y
    ring_curled = landmarks[16].y > landmarks[14].y

    if handedness == "Right":
        thumb_out = landmarks[4].x < landmarks[3].x
    else:
        thumb_out = landmarks[4].x > landmarks[3].x

    return index_up and pinky_up and middle_curled and ring_curled and thumb_out


def both_rock(left_landmarks, right_landmarks):
    if left_landmarks is None or right_landmarks is None:
        return False
    return is_rock(left_landmarks, "Left") and is_rock(right_landmarks, "Right")

def is_peace(hand_landmarks, handedness):
    landmarks = hand_landmarks.landmark

    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y

    ring_curled = landmarks[16].y > landmarks[14].y
    pinky_curled = landmarks[20].y > landmarks[18].y

    if handedness == "Right":
        thumb_curled = landmarks[4].x > landmarks[3].x
    else:
        thumb_curled = landmarks[4].x < landmarks[3].x

    return index_up and middle_up and ring_curled and pinky_curled and thumb_curled

def is_l_shape(hand_landmarks, handedness):
    landmarks = hand_landmarks.landmark

    index_up = landmarks[8].y < landmarks[6].y < landmarks[5].y

    if handedness == "Right":
        thumb_out = landmarks[4].x < landmarks[3].x < landmarks[2].x
    else:
        thumb_out = landmarks[4].x > landmarks[3].x > landmarks[2].x

    # Other fingers must be curled
    middle_curled = landmarks[12].y > landmarks[10].y
    ring_curled = landmarks[16].y > landmarks[14].y
    pinky_curled = landmarks[20].y > landmarks[18].y

    return index_up and thumb_out and middle_curled and ring_curled and pinky_curled


def open_img(is_detected, image, visible,x,y, title):
    if is_detected:
        cv2.imshow(title, image)
        cv2.moveWindow(title, x, y)
        return True
    else:
        if visible:
            cv2.destroyWindow(title)
        return False


def run_hand_tracking(cam):

    heart_hands_sticker = cv2.imread("assets/heart_hands.png")
    heart_hands_sticker = cv2.resize(heart_hands_sticker, (500, 500))

    hands_closed = cv2.imread("assets/punys-sticker.png")
    hands_closed = cv2.resize(hands_closed, (500, 500))

    rock = cv2.imread("assets/rock.png")
    rock = cv2.resize(rock, (500, 500))

    peace = cv2.imread("assets/slay.png")
    peace = cv2.resize(peace, (500, 500))

    heart_hands_sticker_visible = False
    hands_closed_visible = False
    rocks_visible = False
    peace_visible = False

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while cam.isOpened():
            success, frame = cam.read()
            if not success:
                print("Empty Frame! Skipping")
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            is_hand_okay = False
            left_landmarks = None
            right_landmarks = None
            is_hands_heart = False
            l_shape = False
            both_fists_detected = False
            both_rock_detected = False
            peace_detected = False

            if results.multi_hand_landmarks:
                for hand_landmarks, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
                    handedness = hand_info.classification[0].label
                    if handedness == "Right":
                        right_landmarks = hand_landmarks
                    else:
                        left_landmarks = hand_landmarks

                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=hand_landmarks,
                        connections=mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
                        connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style(),
                    )
                    if left_landmarks and right_landmarks:
                        is_hands_heart = is_hands_heart or hands_heart(left_landmarks, right_landmarks)
                        both_fists_detected = both_fists(left_landmarks, right_landmarks)
                        both_rock_detected = both_rock(left_landmarks, right_landmarks)
                    is_hand_okay = is_hand_okay or is_ok(hand_landmarks)
                    l_shape = l_shape or is_l_shape(hand_landmarks, handedness)
                    peace_detected = peace_detected or is_peace(hand_landmarks,handedness)


            heart_hands_sticker_visible = open_img(is_hands_heart, heart_hands_sticker, heart_hands_sticker_visible,500,0,"Belle")
            hands_closed_visible = open_img(both_fists_detected, hands_closed, hands_closed_visible,500,0, "Punys")
            rocks_visible = open_img(both_rock_detected,rock,rocks_visible,500,0,"Rock")
            peace_visible = open_img(peace_detected, peace, peace_visible, 500,0, "Peace")

            cv2.imshow("Hand tracking", cv2.flip(frame, 1))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


if __name__ == "__main__":
    cam = cv2.VideoCapture(index=0)
    try:
        run_hand_tracking(cam)
    finally:
        cam.release()
        cv2.destroyAllWindows()
