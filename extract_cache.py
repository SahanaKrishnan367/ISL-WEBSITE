import os, re
import cv2
import numpy as np
import mediapipe as mp

DATA_DIR = r'C:\ISL_Project\data'
CACHE_DIR = r'C:\ISL_Project\cache'
FACE_POINTS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
               33, 133, 362, 263, 61, 291, 13, 14]

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
os.makedirs(CACHE_DIR, exist_ok=True)


def hand_vector(lms, w, h):
    p = np.array([[l.x * w, l.y * h, l.z * w] for l in lms.landmark])
    scale = np.linalg.norm(p[9] - p[0]) + 1e-6
    wrist_pos = np.array([lms.landmark[0].x, lms.landmark[0].y, lms.landmark[0].z])
    return ((p - p[0]) / scale).flatten(), wrist_pos


def face_arrays(lms, w, h):
    p = np.array([[l.x * w, l.y * h, l.z * w] for l in lms.landmark])
    iod = np.linalg.norm(p[33] - p[263]) + 1e-6                 # distance between outer eye corners
    pts = ((p[FACE_POINTS] - p[1]) / iod).flatten()            # 54 values, nose-centred

    def d(a, b):
        return np.linalg.norm(p[a][:2] - p[b][:2])
    eyeL, eyeR, mouth_w = d(33, 133) + 1e-6, d(263, 362) + 1e-6, d(61, 291) + 1e-6
    expr = np.array([
        d(105, 159) / eyeL,                                     # left brow height above eye
        d(334, 386) / eyeR,                                     # right brow height above eye
        d(159, 145) / eyeL,                                     # left eye openness
        d(386, 374) / eyeR,                                     # right eye openness
        d(13, 14) / mouth_w,                                    # mouth opening
        mouth_w / iod,                                          # mouth width
        (p[13][1] - (p[61][1] + p[291][1]) / 2) / iod,          # mouth corners up (+) or down (-)
        np.arctan2(p[263][1] - p[33][1], p[263][0] - p[33][0]), # head tilt
        (p[1][0] - (p[33][0] + p[263][0]) / 2) / iod,           # head turn
        (p[1][1] - (p[33][1] + p[263][1]) / 2) / iod,           # head nod
    ])
    return pts, expr


def process_video(path):
    cap = cv2.VideoCapture(path)
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    pose = mp_pose.Pose(model_complexity=0, min_detection_confidence=0.5)
    face = mp_face.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.3)
    H, FP, E, hand_ok, face_ok = [], [], [], [], []
    nose_xy = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fh, fw = frame.shape[:2]
        half = int(0.185 * fh)        # face crop scales with video height (about 200 px for 1080p)
        small = cv2.resize(frame, (640, int(fh * 640 / fw))) if fw > 640 else frame
        sh, sw = small.shape[:2]
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        hr, pr = hands.process(rgb_small), pose.process(rgb_small)
        if pr.pose_landmarks:
            n = pr.pose_landmarks.landmark[0]
            nose_xy = (n.x * fw, n.y * fh)

        hv = np.zeros(132)   # [left 63 | right 63 | left wrist 3 | right wrist 3]
        got_hand = bool(hr.multi_hand_landmarks and hr.multi_handedness)
        if got_hand:
            for lms, hd in zip(hr.multi_hand_landmarks, hr.multi_handedness):
                shape, wrist = hand_vector(lms, sw, sh)
                if hd.classification[0].label == 'Left':
                    hv[0:63], hv[126:129] = shape, wrist
                else:
                    hv[63:126], hv[129:132] = shape, wrist

        fp, ex, got_face = np.full(54, np.nan), np.full(10, np.nan), False
        if nose_xy is not None:
            cx, cy = nose_xy
            x1, x2 = int(max(0, cx - half)), int(min(fw, cx + half))
            y1, y2 = int(max(0, cy - half)), int(min(fh, cy + half))
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                fr = face.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if fr.multi_face_landmarks:
                    fp, ex = face_arrays(fr.multi_face_landmarks[0], crop.shape[1], crop.shape[0])
                    got_face = True
        H.append(hv); FP.append(fp); E.append(ex)
        hand_ok.append(got_hand); face_ok.append(got_face)
    cap.release(); hands.close(); pose.close(); face.close()
    return (np.array(H), np.array(FP), np.array(E),
            np.array(hand_ok), np.array(face_ok))


videos = []
for root, _, files in os.walk(DATA_DIR):
    for fn in files:
        if fn.lower().endswith(('.mov', '.mp4')):
            videos.append(os.path.join(root, fn))
videos.sort()
print(f'Found {len(videos)} videos')

done = 0
for i, path in enumerate(videos, 1):
    label = re.sub(r'^\s*\d+\.\s*', '', os.path.basename(os.path.dirname(path))).strip().lower()
    out = os.path.join(CACHE_DIR, f'{label}__{os.path.splitext(os.path.basename(path))[0]}.npz')
    if os.path.exists(out):
        done += 1
        continue
    H, FP, E, hok, fok = process_video(path)
    if len(H) == 0:
        print('  skipped (no frames):', path)
        continue
    np.savez_compressed(out, hand=H, face=FP, expr=E, hand_ok=hok, face_ok=fok,
                        label=label, video=path)
    print(f'[{i}/{len(videos)}] {label:12s} frames={len(H)} hand_ok={hok.mean():.0%} face_ok={fok.mean():.0%}')

print(f'\nDone. {len(os.listdir(CACHE_DIR))} files in {CACHE_DIR} ({done} were already there)')