import os, re, glob
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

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
    for ok, sl in parts[2:]:
        w = H[:, sl][ok]
        if len(w) > 1:
            sp = np.linalg.norm(np.diff(w, axis=0), axis=1)
            feats.append(np.array([sp.mean(), sp.max()]))
        else:
            feats.append(np.zeros(2))
    feats.append(np.array([left_ok.mean(), right_ok.mean()]))
    return np.concatenate(feats)


def expr_features(E, face_ok):
    valid = np.where(face_ok)[0]
    if len(valid) < 3:
        return np.zeros(50)
    base = np.median(E[valid[:5]], axis=0)
    D = E - base
    feats = []
    for s in segs(len(E)):
        d = D[s]
        d = d[~np.isnan(d).any(1)]
        feats.append(d.mean(0) if len(d) else np.zeros(10))
    Dv = D[~np.isnan(D).any(1)]
    feats += [Dv.max(0), Dv.min(0)]
    return np.concatenate(feats)


rows = []
for f in sorted(glob.glob(os.path.join(CACHE, '*.npz'))):
    z = np.load(f, allow_pickle=True)
    video = str(z['video'])
    num = int(re.findall(r'(\d+)', os.path.basename(video))[-1])
    rows.append((str(z['label']), num, hand_features(z['hand']), expr_features(z['expr'], z['face_ok'])))
labels = pd.Series([r[0] for r in rows])
rows = [r for r, k in zip(rows, labels.map(labels.value_counts()) >= 5) if k]
y = np.array([r[0] for r in rows]); nums = np.array([r[1] for r in rows])
Xh = np.array([r[2] for r in rows]); Xe = np.array([r[3] for r in rows])

order = np.argsort(nums)
grp = np.zeros(len(nums), dtype=int)
grp[order] = (np.diff(nums[order], prepend=nums[order][0]) > 20).cumsum()

print('Videos per recording group and word:')
print(pd.crosstab(grp, y).to_string())

sets = {'Hand only': Xh, 'Expression only': Xe, 'Hand + Expression': np.hstack([Xh, Xe])}
models = {'Random Forest': lambda: RandomForestClassifier(n_estimators=300, random_state=42),
          'SVM': lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10))}
pairs = [('happy', 'sad'), ('beautiful', 'ugly'), ('loud', 'quiet')]   # fixed in advance, report all three

for a, b in pairs:
    m = np.isin(y, [a, b])
    ys, gs = y[m], grp[m]
    k = min(5, len(set(gs)))
    chance = max((ys == a).mean(), (ys == b).mean()) * 100
    print(f'\n{a} vs {b}: {m.sum()} videos, {len(set(gs))} groups, guessing baseline {chance:.0f}%')
    if k < 2:
        print('  not enough groups'); continue
    for fs, X in sets.items():
        Xs = X[m]
        for mn, make in models.items():
            correct = tested = skipped = 0
            for tr, te in GroupKFold(n_splits=k).split(Xs, ys, gs):
                if len(set(ys[tr])) < 2:
                    skipped += 1; continue
                mdl = make().fit(Xs[tr], ys[tr])
                correct += int((mdl.predict(Xs[te]) == ys[te]).sum()); tested += len(te)
            acc = correct / tested * 100 if tested else float('nan')
            print(f'  {mn:14s} {fs:18s} acc={acc:5.1f}  (tested {tested} videos, skipped folds {skipped})')