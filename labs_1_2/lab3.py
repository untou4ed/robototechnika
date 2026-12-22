from pathlib import Path
import time

import cv2
import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

folder = Path(__file__).parent

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
font = ImageFont.truetype(str(Path(get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 26)


def detect_face(frame, fps=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    messages = []

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        roi = gray[y:y + h, x:x + w]

        eyes = eye_cascade.detectMultiScale(roi[:h // 2, :], 1.1, 5,
                                            minSize=(w // 10, h // 10))
        left_eyes = [eye for eye in eyes if eye[0] + eye[2] / 2 < w / 2]
        right_eyes = [eye for eye in eyes if eye[0] + eye[2] / 2 >= w / 2]
        for group in (left_eyes, right_eyes):
            if group:
                ex, ey, ew, eh = max(group, key=lambda eye: eye[2] * eye[3])
                cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 0, 0), 2)
        if not (left_eyes and right_eyes):
            messages.append('Открой глаза')

        smiles = smile_cascade.detectMultiScale(roi[h // 2:, :], 1.3, 18,
                                                minSize=(int(w * 0.22), int(h * 0.07)))
        if len(smiles) > 0:
            sx, sy, sw, sh = max(smiles, key=lambda smile: smile[2] * smile[3])
            sy += h // 2
            cv2.rectangle(frame, (x + sx, y + sy), (x + sx + sw, y + sy + sh), (0, 0, 255), 2)
        else:
            messages.append('Улыбнись')

    if messages:
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        for i, message in enumerate(messages):
            draw.text((10, 40 + i * 32), message, font=font, fill='white',
                      stroke_width=2, stroke_fill='black')
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    if fps is not None:
        cv2.putText(frame, f'FPS: {fps:.1f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 0), 3)
        cv2.putText(frame, f'FPS: {fps:.1f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 1)
    return frame


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Не удалось открыть камеру')
        return

    start_time = previous_time = time.time()
    count = 0
    screenshot = 1

    while True:
        current_time = time.time()
        time_difference = current_time - previous_time
        fps = 1 / time_difference if count > 0 and time_difference > 0 else 0
        previous_time = current_time

        ret, frame = cap.read()
        if not ret:
            break
        frame = detect_face(frame, fps)
        count += 1
        cv2.imshow('Face detection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            while (folder / f'lab3_{screenshot}.jpg').exists():
                screenshot += 1
            cv2.imwrite(str(folder / f'lab3_{screenshot}.jpg'), frame)
            screenshot += 1

    average_fps = count / (time.time() - start_time)
    print(f'Среднее FPS: {average_fps:.2f}')
    (folder / 'lab3_fps.txt').write_text(f'{average_fps:.2f}\n', encoding='utf-8')
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
