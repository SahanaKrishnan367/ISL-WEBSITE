import os, re
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

DATA_DIR = r'C:\ISL_Project\data'
OUT_CSV = 'features.csv'
HALF = 200   # face is searched in a 400 x 400 pixel square around the nose

# 18 face key points: eyebrows (10), eyes (4), mouth (4)
FACE_POINTS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
               33, 133, 362, 263, 61, 291, 13, 14]

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_pose = mp.solutions.pose


def hand_vector(lms, w, h):
    p = np.array([[l.x * w, l.y * h, l.z * w] for l in lms.landmark])   # 21 x 3, pixel units
    scale = np.linalg.norm(p[9] - p[0]) + 1e-6                          # wrist to middle-finger base
    wrist_pos = np.array([lms.landmark[0].x, lms.landmark[0].y, lms.landmark[0].z])
    return ((p - p[0]) / scale).flatten(), wrist_pos                    # 63 values, 3 values


def face_vector(lms, w, h):
    p = np.array([[l.x * w, l.y * h, l.z * w] for l in lms.landmark])   # 468 x 3, pixel units
    nose = p[1]
    scale = np.linalg.norm(p[33] - p[263]) + 1e-6                       # distance between outer eye corners
    return ((p[FACE_POINTS] - nose) / scale).flatten()                  # 54 values


def process_video(path):
    cap = cv2.VideoCapture(path)
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    pose = mp_pose.Pose(model_complexity=0, min_detection_confidence=0.5)
    face = mp_face.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.3)
    H, F, hand_seen, face_seen = [], [], 0, 0
    nose_xy = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fh, fw = frame.shape[:2]

        # hands and pose: whole frame, resized to 640 wide for speed
        small = cv2.resize(frame, (640, int(fh * 640 / fw))) if fw > 640 else frame
        sh, sw = small.shape[:2]
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        hr = hands.process(rgb_small)
        pr = pose.process(rgb_small)
        if pr.pose_landmarks:                                   # locate the nose, remember it if pose is lost
            nose = pr.pose_landmarks.landmark[0]
            nose_xy = (nose.x * fw, nose.y * fh)

        hv = np.zeros(132)   # [left 63 | right 63 | left wrist 3 | right wrist 3]
        if hr.multi_hand_landmarks and hr.multi_handedness:
            hand_seen += 1
            for lms, hd in zip(hr.multi_hand_landmarks, hr.multi_handedness):
                shape, wrist = hand_vector(lms, sw, sh)
                if hd.classification[0].label == 'Left':
                    hv[0:63], hv[126:129] = shape, wrist
                else:
                    hv[63:126], hv[129:132] = shape, wrist

        # face: 400 x 400 crop around the nose at full resolution
        fv = np.zeros(54)
        if nose_xy is not None:
            cx, cy = nose_xy
            x1, x2 = int(max(0, cx - HALF)), int(min(fw, cx + HALF))
            y1, y2 = int(max(0, cy - HALF)), int(min(fh, cy + HALF))
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                fr = face.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if fr.multi_face_landmarks:
                    face_seen += 1
                    fv = face_vector(fr.multi_face_landmarks[0], crop.shape[1], crop.shape[0])
        H.append(hv)
        F.append(fv)
    cap.release(); hands.close(); pose.close(); face.close()
    return np.array(H), np.array(F), hand_seen, face_seen


def summarise(M):
    return np.concatenate([M.mean(axis=0), M.std(axis=0)])


hand_base = ([f'L{j}_{c}' for j in range(21) for c in 'xyz'] +
             [f'R{j}_{c}' for j in range(21) for c in 'xyz'] +
             [f'wL_{c}' for c in 'xyz'] + [f'wR_{c}' for c in 'xyz'])
face_base = [f'p{j}_{c}' for j in range(18) for c in 'xyz']
h_cols = [f'h_{n}_{s}' for s in ('mean', 'std') for n in hand_base]
f_cols = [f'f_{n}_{s}' for s in ('mean', 'std') for n in face_base]

videos = []
for root, _, files in os.walk(DATA_DIR):
    for fn in files:
        if fn.lower().endswith('.mov'):
            videos.append(os.path.join(root, fn))
videos.sort()
print(f'Found {len(videos)} videos')

rows = []
for i, path in enumerate(videos, 1):
    label = re.sub(r'^\s*\d+\.\s*', '', os.path.basename(os.path.dirname(path))).strip().lower()
    H, F, hs, fs = process_video(path)
    if len(H) == 0:
        print(f'  skipped (no frames): {path}')
        continue
    n = len(H)
    rows.append([label, path, n, hs / n, fs / n, *summarise(H), *summarise(F)])
    print(f'[{i}/{len(videos)}] {label:10s} frames={n} hand_seen={hs/n:.0%} face_seen={fs/n:.0%}')

cols = ['label', 'video', 'frames', 'hand_rate', 'face_rate'] + h_cols + f_cols
df = pd.DataFrame(rows, columns=cols)
df.to_csv(OUT_CSV, index=False)

print('\nSaved', OUT_CSV)
print('Videos per word:\n', df['label'].value_counts().to_string())
print('Hand-only features:', len(h_cols), '| Face features:', len(f_cols), '| Fused:', len(h_cols) + len(f_cols))
print('Average hand detection rate: {:.0%}'.format(df['hand_rate'].mean()))
print('Average face detection rate: {:.0%}'.format(df['face_rate'].mean()))
print('Videos with face rate below 50%:', int((df['face_rate'] < 0.5).sum()))