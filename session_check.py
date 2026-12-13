import re, os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv('features.csv')
df = df[df.groupby('label')['label'].transform('size') >= 5].reset_index(drop=True)
df['num'] = df['video'].map(lambda p: int(re.findall(r'(\d+)', os.path.basename(p))[-1]))
print(df.groupby('label')['num'].agg(['count', 'min', 'max']).to_string())

d = df.sort_values('num').reset_index(drop=True)
d['group'] = (d['num'].diff().fillna(0) > 20).cumsum()
print('\nRecording groups found:', d['group'].nunique())
print(d.groupby('group').size().to_string())

hand_cols = [c for c in d.columns if c.startswith('h_')]
face_cols = [c for c in d.columns if c.startswith('f_')]
k = min(5, d['group'].nunique())
if k < 2:
    raise SystemExit('Not enough groups for a grouped test')
cv = GroupKFold(n_splits=k)
sets = {'Hand only': hand_cols, 'Face only': face_cols, 'Hand + Face': hand_cols + face_cols}
models = {'Random Forest': RandomForestClassifier(n_estimators=300, random_state=42),
          'SVM': make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10))}
print(f'\nGrouped {k}-fold (test videos come from unseen recording groups):')
for fs, cols in sets.items():
    for m, model in models.items():
        pred = cross_val_predict(model, d[cols], d['label'], cv=cv, groups=d['group'])
        print(f'{m:14s} {fs:12s} acc={accuracy_score(d["label"], pred)*100:5.1f}  '
              f'f1={f1_score(d["label"], pred, average="macro"):.3f}')