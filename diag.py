import cv2, pandas as pd

d = pd.read_csv('features.csv')
print(d.groupby('label')['face_rate'].agg(['count', 'mean', 'min', 'max']).round(2).to_string())
print('\nVideos with face rate below 50%:', (d.face_rate < 0.5).sum(), 'of', len(d))

pick = pd.concat([d.nsmallest(3, 'face_rate'), d.nlargest(1, 'face_rate')])
print()
for i, (_, r) in enumerate(pick.iterrows()):
    cap = cv2.VideoCapture(r['video'])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        continue
    h, w = fr.shape[:2]
    print(f'diag_{i}.png  face_rate={r["face_rate"]:.2f}  size={w}x{h}  ...{r["video"][-40:]}')
    cv2.line(fr, (0, int(h * 0.45)), (w, int(h * 0.45)), (0, 255, 0), 4)
    cv2.imwrite(f'diag_{i}.png', cv2.resize(fr, (w // 2, h // 2)))