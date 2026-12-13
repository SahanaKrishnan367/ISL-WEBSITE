import re, os, pandas as pd
df = pd.read_csv('features.csv')
df = df[df.groupby('label')['label'].transform('size') >= 5].reset_index(drop=True)
df['num'] = df['video'].map(lambda p: int(re.findall(r'(\d+)', os.path.basename(p))[-1]))
d = df.sort_values('num').reset_index(drop=True)
d['group'] = (d['num'].diff().fillna(0) > 20).cumsum()
print(pd.crosstab(d['group'], d['label']))