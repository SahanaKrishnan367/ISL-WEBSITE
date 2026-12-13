import cv2, glob, mediapipe as mp

files = glob.glob(r'C:\ISL_Project\data\**\*.MOV', recursive=True)
path = [f for f in files if 'happy' in f.lower()][0]
print(path)
mp_face = mp.solutions.face_mesh

def rate(max_w=None, crop_top=None, conf=0.5, rotate=None):
    cap = cv2.VideoCapture(path)
    fm = mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=conf, min_tracking_confidence=conf)
    n = seen = 0
    size = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if rotate is not None:
            fr = cv2.rotate(fr, rotate)
        if crop_top:
            fr = fr[: int(fr.shape[0] * crop_top)]
        if max_w and fr.shape[1] > max_w:
            fr = cv2.resize(fr, (max_w, int(fr.shape[0] * max_w / fr.shape[1])))
        size = fr.shape[:2]
        n += 1
        if fm.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).multi_face_landmarks:
            seen += 1
    cap.release(); fm.close()
    return f'{seen}/{n} frames, frame size (h, w) = {size}'

print('original size       :', rate())
print('resized to 640 wide :', rate(max_w=640))
print('top 45% crop        :', rate(crop_top=0.45))
print('top 45%, conf 0.3   :', rate(crop_top=0.45, conf=0.3))
print('rotated 90 clockwise:', rate(rotate=cv2.ROTATE_90_CLOCKWISE))