from pathlib import Path
import sys
import time

import cv2
import numpy as np

folder = Path(__file__).parent

lower_yellow = np.array([20, 100, 60])
upper_yellow = np.array([35, 255, 255])

lower_pink = np.array([140, 50, 80])
upper_pink = np.array([179, 255, 255])


def detect_object(frame, lower_color, upper_color):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_color, upper_color)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    text = 'Object not found'
    center = None

    if contours:
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) > 250:
            M = cv2.moments(contour)
            if M['m00'] != 0:
                x = int(M['m10'] / M['m00'])
                y = int(M['m01'] / M['m00'])
                cv2.drawContours(frame, [contour], -1, (0, 255, 0), 3)
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
                text = f'Center: ({x}, {y})'
                center = (x, y)

    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 0), 3)
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 1)
    return center


def main():
    camera = 'camera' in sys.argv
    source = 0 if camera else str(folder / 'catball.mp4')
    lower_color = lower_pink if camera else lower_yellow
    upper_color = upper_pink if camera else upper_yellow
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print('Не удалось открыть камеру или видео')
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = 1 if camera or fps <= 0 else int(1000 / fps)
    screenshot = 1

    while True:
        start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        detect_object(frame, lower_color, upper_color)
        cv2.imshow('Color detection', frame)

        elapsed = int((time.time() - start) * 1000)
        key = cv2.waitKey(max(1, delay - elapsed)) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            prefix = 'camera' if camera else 'video'
            cv2.imwrite(str(folder / f'{prefix}_{screenshot}.jpg'), frame)
            screenshot += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
