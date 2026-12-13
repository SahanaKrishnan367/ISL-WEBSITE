import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv('features.csv')
df = df[df.groupby('label')['label'].transform('size') >= 5].reset_index(drop=True)
face_cols = [c for c in df.columns if c.startswith('f_')]
y = df['label']
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {'Random Forest': RandomForestClassifier(n_estimators=300, random_state=42),
          'SVM': make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10))}
for name, model in models.items():
    pred = cross_val_predict(model, df[face_cols], y, cv=cv)
    print(f'\n{name}, FACE ONLY: accuracy = {accuracy_score(y, pred)*100:.1f}%')
    print(classification_report(y, pred, zero_division=0))