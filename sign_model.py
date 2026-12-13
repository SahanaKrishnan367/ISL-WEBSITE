import os
import tempfile
import time

import cv2
import numpy as np


MAX_FRAMES = 250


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


def make_hands():
    import mediapipe as mp
    return mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5)


def predict_video(data, ext, mirror, bundle, progress=None):
    """Run the same hand-only video feature extraction used by the Streamlit app."""
    model, train_fps = bundle['model'], bundle['fps']
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp.write(data)
    tmp.close()
    hands = make_hands()
    try:
        cap = cv2.VideoCapture(tmp.name)
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or not np.isfinite(src_fps) or src_fps < 1 or src_fps > 120:
            src_fps = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        step, next_take, i, taken = src_fps / train_fps, 0.0, 0, 0
        H, cands = [], []
        t0 = time.time()
        while taken < MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            if i + 1e-9 >= next_take:
                next_take += step
                taken += 1
                if mirror:
                    frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]
                small = cv2.resize(frame, (640, int(fh * 640 / fw))) if fw > 640 else frame
                sh, sw = small.shape[:2]
                res = hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                hv = np.zeros(132)
                pts = []
                if res.multi_hand_landmarks and res.multi_handedness:
                    for lms, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                        shape, wrist = hand_vector(lms, sw, sh)
                        if hd.classification[0].label == 'Left':
                            hv[0:63], hv[126:129] = shape, wrist
                        else:
                            hv[63:126], hv[129:132] = shape, wrist
                        pts.append(np.array([[l.x, l.y] for l in lms.landmark]))
                H.append(hv)
                if pts and taken % 4 == 0:
                    cands.append((small.copy(), pts))
                if progress and total:
                    progress.progress(min(1.0, i / total))
            i += 1
        cap.release()
        t_extract = time.time() - t0
    finally:
        hands.close()
        try:
            os.remove(tmp.name)
        except OSError:
            pass

    if len(H) < 5:
        return {'error': 'The video is too short or could not be read.'}
    H = np.array(H)
    seen = float((np.abs(H[:, :126]).sum(1) > 0).mean())
    both = float(((np.abs(H[:, 0:63]).sum(1) > 0) & (np.abs(H[:, 63:126]).sum(1) > 0)).mean())
    t1 = time.time()
    probs = model.predict_proba(hand_features(H).reshape(1, -1))[0]
    t_cls = (time.time() - t1) * 1000
    snapshot = None
    if cands:
        img, pts = cands[len(cands) // 2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for arr in pts:
            for x, y in arr:
                cv2.circle(img, (int(x * img.shape[1]), int(y * img.shape[0])), 3, (255, 220, 0), -1)
        snapshot = img
    order = np.argsort(probs)[::-1]
    return {'words': [str(model.classes_[k]) for k in order], 'probs': [float(probs[k]) for k in order],
            'seen': seen, 'both': both, 'frames': len(H), 'fps': len(H) / max(t_extract, 1e-6),
            'cls_ms': t_cls, 'snapshot': snapshot}
