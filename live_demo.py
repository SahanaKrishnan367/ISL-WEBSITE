import time
import numpy as np
import cv2
import joblib
import mediapipe as mp

mp_hands = mp.solutions.hands
bundle = joblib.load('isl_model.joblib')
model, TRAIN_FPS = bundle['model'], bundle['fps']
RECORD_SECONDS = 3.0


def segs(n):
    idx = np.arange(n)
    return [idx[i * n // 3:(i + 1) * n // 3] for i in range(3)]


def hand_features(H):
    left_ok = np.abs(H[:, 0:63]).sum(1) > 0
    right_ok = np.abs(H[:, 63:126]).sum(1) > 0
    parts = ((left_ok, slice(0, 63)), (right_ok, slice(63, 126)),
             (left_ok, slice(126, 129)), (right_ok, slice(129, 132)))
    feats = []
    for s in segs(len(H)):
        for ok, sl in parts:
            m = ok[s]
            size = sl.stop - sl.start
            feats.append(H[s][m][:, sl].mean(0) if m.any() else np.zeros(size))
    for ok, sl in parts[2:]:
        w = H[:, sl][ok]
        if len(w) > 1:
            sp = np.linalg.norm(np.diff(w, axis=0), axis=1)
            feats.append(np.array([sp.mean(), sp.max()]))
        else:
            feats.append(np.zeros(2))
    feats.append(np.array([left_ok.mean(), right_ok.mean()]))
    return np.concatenate(feats)


def hand_vector(lms, w, h):
    p = np.array([[l.x * w, l.y * h, l.z * w] for l in lms.landmark])
    scale = np.linalg.norm(p[9] - p[0]) + 1e-6
    wrist_pos = np.array([lms.landmark[0].x, lms.landmark[0].y, lms.landmark[0].z])
    return ((p - p[0]) / scale).flatten(), wrist_pos


def frame_vector(hands, frame):
    fh, fw = frame.shape[:2]
    small = cv2.resize(frame, (640, int(fh * 640 / fw))) if fw > 640 else frame
    sh, sw = small.shape[:2]
    hr = hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    hv = np.zeros(132)
    if hr.multi_hand_landmarks and hr.multi_handedness:
        for lms, hd in zip(hr.multi_hand_landmarks, hr.multi_handedness):
            shape, wrist = hand_vector(lms, sw, sh)
            if hd.classification[0].label == 'Left':
                hv[0:63], hv[126:129] = shape, wrist
            else:
                hv[63:126], hv[129:132] = shape, wrist
    return hv


def resample(frames, times, fps):
    n = max(2, int((times[-1] - times[0]) * fps))
    targets = np.linspace(times[0], times[-1], n)
    idx = [int(np.argmin(np.abs(np.array(times) - t))) for t in targets]
    return [frames[i] for i in idx]


cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
msg, timing = 'Press SPACE to sign a word, q to quit', ''
print('Training frame rate used for resampling:', TRAIN_FPS)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    view = cv2.flip(frame, 1)
    cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(view, timing, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.imshow('ISL demo', view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord(' '):
        frames, times, t0 = [], [], time.time()
        while time.time() - t0 < RECORD_SECONDS:        # record first, process after
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr); times.append(time.time() - t0)
            v = cv2.flip(fr, 1)
            cv2.putText(v, f'RECORDING {RECORD_SECONDS - (time.time() - t0):.1f}s', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            cv2.imshow('ISL demo', v); cv2.waitKey(1)
        cam_fps = len(frames) / RECORD_SECONDS
        frames = resample(frames, times, TRAIN_FPS)
        t1 = time.time()
        H = np.array([frame_vector(hands, f) for f in frames])   # NOT mirrored, like training
        t2 = time.time()
        feats = hand_features(H).reshape(1, -1)
        probs = model.predict_proba(feats)[0]
        t3 = time.time()
        best = int(np.argmax(probs))
        word, conf = model.classes_[best], probs[best]
        hand_seen = (np.abs(H[:, :126]).sum(1) > 0).mean()
        msg = f'{word} ({conf:.0%})' if hand_seen > 0.3 else 'No hands seen - try again'
        fps_proc = len(frames) / (t2 - t1)
        timing = f'cam {cam_fps:.0f} fps | extract {fps_proc:.1f} fps | classify {(t3 - t2) * 1000:.0f} ms'
        print(msg, '|', timing)

cap.release(); hands.close(); cv2.destroyAllWindows()
