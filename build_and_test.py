import os, re, glob
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

CACHE = r'C:\ISL_Project\cache'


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
    for ok, sl in parts[2:]:                     # wrist speed of each hand
        w = H[:, sl][ok]
        if len(w) > 1:
            sp = np.linalg.norm(np.diff(w, axis=0), axis=1)
            feats.append(np.array([sp.mean(), sp.max()]))
        else:
            feats.append(np.zeros(2))
    feats.append(np.array([left_ok.mean(), right_ok.mean()]))
    return np.concatenate(feats)                 # 402 values


def expr_features(E, face_ok):
    valid = np.where(face_ok)[0]
    if len(valid) < 3:
        return np.zeros(50)
    base = np.median(E[valid[:5]], axis=0)       # the signer's own neutral face
    D = E - base
    feats = []
    for s in segs(len(E)):
        d = D[s]
        d = d[~np.isnan(d).any(1)]
        feats.append(d.mean(0) if len(d) else np.zeros(10))
    Dv = D[~np.isnan(D).any(1)]
    feats += [Dv.max(0), Dv.min(0)]
    return np.concatenate(feats)                 # 50 values


rows = []
for f in sorted(glob.glob(os.path.join(CACHE, '*.npz'))):
    z = np.load(f, allow_pickle=True)
    video = str(z['video'])
    num = int(re.findall(r'(\d+)', os.path.basename(video))[-1])
    rows.append((str(z['label']), num, hand_features(z['hand']), expr_features(z['expr'], z['face_ok'])))
print(f'Loaded {len(rows)} videos from cache')

labels = pd.Series([r[0] for r in rows])
keep = labels.map(labels.value_counts()) >= 5
rows = [r for r, k in zip(rows, keep) if k]
y = np.array([r[0] for r in rows])
nums = np.array([r[1] for r in rows])
Xh = np.array([r[2] for r in rows])
Xe = np.array([r[3] for r in rows])
print(f'{len(y)} videos, {len(set(y))} words | hand features: {Xh.shape[1]} | expression features: {Xe.shape[1]}')

order = np.argsort(nums)
grp = np.zeros(len(nums), dtype=int)
grp[order] = (np.diff(nums[order], prepend=nums[order][0]) > 20).cumsum()
k_groups = min(5, len(set(grp)))
print('Recording groups:', len(set(grp)), '\n')

sets = {'Hand only': Xh, 'Expression only': Xe, 'Hand + Expression': np.hstack([Xh, Xe])}
models = {
    'Random Forest': lambda: RandomForestClassifier(n_estimators=300, random_state=42),
    'SVM': lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10)),
    'Neural Network (MLP)': lambda: make_pipeline(
        StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)),
}

results = []
protocols = {'Random split': (StratifiedKFold(5, shuffle=True, random_state=42), None),
             'Unseen sessions': (GroupKFold(n_splits=k_groups), grp)}
for pname, (cv, groups) in protocols.items():
    print(f'=== {pname} ===')
    for fs, X in sets.items():
        for mn, make in models.items():
            pred = cross_val_predict(make(), X, y, cv=cv, groups=groups)
            acc, f1 = accuracy_score(y, pred) * 100, f1_score(y, pred, average='macro')
            results.append({'Protocol': pname, 'Features': fs, 'Model': mn,
                            'Accuracy (%)': round(acc, 1), 'F1': round(f1, 3)})
            print(f'{mn:22s} {fs:18s} acc={acc:5.1f}  f1={f1:.3f}')
    print()

pd.DataFrame(results).to_csv('results_v2.csv', index=False)
print('Saved results_v2.csv') 