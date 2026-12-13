import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(max_num_faces=1)
mp_draw = mp.solutions.drawing_utils

# 18 face key points: eyebrows (10), eyes (4), mouth (4)
FACE_POINTS = [70, 63, 105, 66, 107,
               336, 296, 334, 293, 300,
               33, 133, 362, 263,
               61, 291, 13, 14]

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_res = hands.process(rgb)
    face_res = face_mesh.process(rgb)

    if hand_res.multi_hand_landmarks:
        for hl in hand_res.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

    if face_res.multi_face_landmarks:
        for idx in FACE_POINTS:
            lm = face_res.multi_face_landmarks[0].landmark[idx]
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (0, 255, 0), -1)

    status = f"Hand: {'yes' if hand_res.multi_hand_landmarks else 'no'}  Face: {'yes' if face_res.multi_face_landmarks else 'no'}"
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow('Hand + Face', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()