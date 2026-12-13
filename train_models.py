import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, cross_val_predict)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv('features.csv')
df = df[df.groupby('label')['label'].transform('size') >= 5].reset_index(drop=True)
hand_cols = [c for c in df.columns if c.startswith('h_')]
face_cols = [c for c in df.columns if c.startswith('f_')]
y = df['label']

counts = y.value_counts()
n_splits = int(min(5, counts.min()))
print(f'{len(df)} videos, {y.nunique()} words, {n_splits}-fold cross-validation x3 repeats')
print(counts.to_string(), '\n')

feature_sets = {'Hand only': hand_cols, 'Hand + Face': hand_cols + face_cols}
models = {
    'Random Forest': lambda: RandomForestClassifier(n_estimators=300, random_state=42),
    'SVM': lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10)),
    'Neural Network (MLP)': lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)),
}

cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=3, random_state=42)
rows, f1_by_model = [], {}
for fs_name, cols in feature_sets.items():
    for m_name, make in models.items():
        res = cross_validate(make(), df[cols], y, cv=cv, n_jobs=-1,
                             scoring={'acc': 'accuracy', 'f1': 'f1_macro'})
        acc, f1 = res['test_acc'], res['test_f1']
        rows.append({'Model': m_name, 'Features': f'{fs_name} ({len(cols)})',
                     'Accuracy (%)': f'{acc.mean()*100:.1f} +/- {acc.std()*100:.1f}',
                     'F1-score': f'{f1.mean():.3f} +/- {f1.std():.3f}'})
        if fs_name == 'Hand + Face':
            f1_by_model[m_name] = f1.mean()
        print(f'{m_name:22s} {fs_name:12s} acc={acc.mean()*100:5.1f}  f1={f1.mean():.3f}')

table = pd.DataFrame(rows)
table.to_csv('results.csv', index=False)
print('\n', table.to_string(index=False))

# Confusion matrix for the best Hand + Face model
best = max(f1_by_model, key=f1_by_model.get)
pred = cross_val_predict(models[best](), df[hand_cols + face_cols], y,
                         cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42))
labels = sorted(y.unique())
ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=labels), display_labels=labels).plot(
    xticks_rotation=45, colorbar=False)
plt.title(f'Confusion matrix: {best}, Hand + Face')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=200)

# Detection rates per word (useful for the discussion section)
print('\nDetection rate per word:')
print(df.groupby('label')[['hand_rate', 'face_rate']].mean().round(2).to_string())
print('\nSaved results.csv and confusion_matrix.png')