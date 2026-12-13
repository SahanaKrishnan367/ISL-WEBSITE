import os, re, glob
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

CACHE = r'C:\ISL_Project\cache'
N_NULL = 20
rng = np.random.default_rng(0)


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
    base = np.median(E[valid[:5]], axis=0)       # the signer's own neutral face
    D = E - base
    feats = []
    for s in segs(len(E)):
        d = D[s]
        d = d[~np.isnan(d).any(1)]
        feats.append(d.mean(0) if len(d) else np.zeros(10))
    Dv = D[~np.isnan(D).any(1)]
    if len(Dv) == 0:
        return np.zeros(50)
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
words = sorted(set(y))
print(f'{len(y)} videos, {len(words)} words')
print(pd.Series(y).value_counts().to_string())

order = np.argsort(nums)
grp = np.zeros(len(nums), dtype=int)
grp[order] = (np.diff(nums[order], prepend=nums[order][0]) > 20).cumsum()
print('\nRecording groups (approximate sessions):', len(set(grp)))
k_groups = min(5, len(set(grp)))
# keep only words recorded in at least 5 different sessions
keepw = [w for w in words if len(set(grp[y == w])) >= 5]
m = np.isin(y, keepw)
y, Xh, Xe, grp, nums = y[m], Xh[m], Xe[m], grp[m], nums[m]
words = sorted(set(y))
k_groups = min(5, len(set(grp)))
print('Kept words (>=5 sessions):', words, '->', len(y), 'videos')

# ---------- Part 1: all words together ----------
sets = {'Hand only': Xh, 'Expression only': Xe, 'Hand + Expression': np.hstack([Xh, Xe])}
models = {
    'Random Forest': lambda: RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    'SVM': lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10)),
}
protocols = {'Random split': (StratifiedKFold(5, shuffle=True, random_state=42), None),
             'Unseen sessions': (GroupKFold(n_splits=k_groups), grp)}
print(f'\nChance level (always guessing the biggest word): {pd.Series(y).value_counts(normalize=True).iloc[0]*100:.0f}%')
for pname, (cv, groups) in protocols.items():
    print(f'\n=== All words, {pname} ===')
    for fs, X in sets.items():
        for mn, make in models.items():
            pred = cross_val_predict(make(), X, y, cv=cv, groups=groups)
            print(f'{mn:14s} {fs:18s} acc={accuracy_score(y, pred)*100:5.1f}  '
                  f'f1={f1_score(y, pred, average="macro"):.3f}')

# ---------- Part 2: every word on its own (word vs all others), unseen sessions ----------
print('\n=== Each word vs all others, unseen sessions (balanced accuracy, chance = 0.50) ===')
cv = GroupKFold(n_splits=k_groups)


def ovr(X, yb):
    pred = cross_val_predict(RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                             X, yb, cv=cv, groups=grp)
    return balanced_accuracy_score(yb, pred)


out = []
for w in words:
    yb = (y == w)
    h, e, b = ovr(Xh, yb), ovr(Xe, yb), ovr(np.hstack([Xh, Xe]), yb)
    null = [ovr(Xe, rng.permutation(yb)) for _ in range(N_NULL)]
    n95 = float(np.percentile(null, 95))
    out.append({'word': w, 'videos': int(yb.sum()), 'hand': round(h, 2), 'expression': round(e, 2),
                'hand+expr': round(b, 2), 'gain': round(b - h, 2), 'null95': round(n95, 2),
                'expr_beats_chance': e > n95})
    print(f'{w:12s} n={int(yb.sum()):2d}  hand={h:.2f}  expr={e:.2f} (chance 95% line {n95:.2f})  '
          f'both={b:.2f}  gain={b-h:+.2f}')

res = pd.DataFrame(out)
res.to_csv('results_7words.csv', index=False)
print('\nWords where expression-only beats the chance line:', int(res.expr_beats_chance.sum()), 'of', len(res))
print('Expected by luck alone at the 95% line: about', round(0.05 * len(res), 1))
print('Average gain from adding expression:', round(res.gain.mean(), 3))
print('Saved results_7words.csv')