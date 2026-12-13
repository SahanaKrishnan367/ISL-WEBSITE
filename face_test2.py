import cv2, glob, os, mediapipe as mp

files = glob.glob(r'C:\ISL_Project\data\**\*.MOV', recursive=True)
names = ['MVI_9289', 'MVI_9290', 'MVI_9291', 'MVI_5336']   # 3 failing, 1 working
pose_mod, face_mod = mp.solutions.pose, mp.solutions.face_mesh
HALF = 200   # crop is 400 x 400 pixels around the nose


def rate(path):
    cap = cv2.VideoCapture(path)
    ps = pose_mod.Pose(model_complexity=0, min_detection_confidence=0.5)
    fm = face_mod.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.3)
    n = seen = 0
    last = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        small = cv2.resize(fr, (640, int(h * 640 / w)))
        pr = ps.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        n += 1
        if pr.pose_landmarks:
            nose = pr.pose_landmarks.landmark[0]
            last = (nose.x * w, nose.y * h)
        if last is None:
            continue
        cx, cy = last
        x1, x2 = int(max(0, cx - HALF)), int(min(w, cx + HALF))
        y1, y2 = int(max(0, cy - HALF)), int(min(h, cy + HALF))
        crop = fr[y1:y2, x1:x2]
        if crop.size and fm.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).multi_face_landmarks:
            seen += 1
    cap.release(); ps.close(); fm.close()
    return f'{seen}/{n} frames ({seen / max(n, 1):.0%})'


for nm in names:
    match = [f for f in files if nm in f]
    if match:
        print(f'{nm}: {rate(match[0])}')
    else:
        print(f'{nm}: file not found')