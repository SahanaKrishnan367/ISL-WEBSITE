import os, glob
import numpy as np
import cv2
import joblib
from sklearn.ensemble import RandomForestClassifier

CACHE = r'C:\ISL_Project\cache'
WORDS = ['good evening', 'good night', 'happy', 'loud', 'pleased', 'quiet', 'thank you']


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


X, y, fps_list = [], [], []
for f in sorted(glob.glob(os.path.join(CACHE, '*.npz'))):
    z = np.load(f, allow_pickle=True)
    label = str(z['label'])
    if label not in WORDS:
        continue
    X.append(hand_features(z['hand'])); y.append(label)
    if len(fps_list) < 5:
        cap = cv2.VideoCapture(str(z['video']))
        fps_list.append(cap.get(cv2.CAP_PROP_FPS)); cap.release()

X, y = np.array(X), np.array(y)
print(f'{len(y)} videos, {len(set(y))} words')
for w in WORDS:
    print(f'  {w:14s} {(y == w).sum()}')
fps = float(np.median([v for v in fps_list if v > 0])) if any(v > 0 for v in fps_list) else 30.0
print('Training video frame rate (median of 5):', fps)

model = RandomForestClassifier(n_estimators=300, random_state=42).fit(X, y)
joblib.dump({'model': model, 'fps': fps, 'words': WORDS}, 'isl_model.joblib')
print('Saved isl_model.joblib')
