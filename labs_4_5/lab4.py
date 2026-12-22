from pathlib import Path
import sys
import time

import cv2
import numpy as np

folder = Path(__file__).parent
photos = folder / 'board_photos'
board_size = (9, 6)  # Число внутренних углов: 10 x 7 клеток.
square_size = 0.025  # Размер клетки в метрах (25 мм).
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def capture_photos():
    photos.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Не удалось открыть камеру')
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    count = len(list(photos.glob('*.jpg')))
    number = 1
    status = ''
    status_until = 0
    cv2.namedWindow('Camera calibration', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Camera calibration', 960, 540)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, board_size, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
        preview = frame.copy()
        if found:
            cv2.drawChessboardCorners(preview, board_size, corners, found)
        text = f'Photos: {count} / 10 minimum | ' + ('Board found' if found else 'Board not found')
        cv2.rectangle(preview, (0, 0), (preview.shape[1], 100), (0, 0, 0), -1)
        cv2.putText(preview, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        message = status if time.monotonic() < status_until else 'SPACE or S - save | Q or ESC - finish'
        cv2.putText(preview, message, (12, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow('Camera calibration', preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        if key in (ord('s'), ord('S'), 32):
            if not found:
                status = 'NOT SAVED: show the whole board'
                print('Фото не сохранено: доска не найдена.', flush=True)
            else:
                while (photos / f'board_{number:02d}.jpg').exists():
                    number += 1
                if cv2.imwrite(str(photos / f'board_{number:02d}.jpg'), frame):
                    count += 1
                    status = f'SAVED! Photo {count}'
                    print(f'Сохранено фото {count}', flush=True)
                else:
                    status = 'ERROR: could not save photo'
            status_until = time.monotonic() + 2

    cap.release()
    cv2.destroyAllWindows()


def calibrate():
    object_points = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    object_points[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    object_points *= square_size
    objpoints = []
    imgpoints = []
    image_size = None

    for path in sorted(photos.glob('*.jpg')) + sorted(photos.glob('*.png')):
        image = cv2.imread(str(path))
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, board_size, None)
        if not found or (image_size is not None and gray.shape[::-1] != image_size):
            print(f'Пропущено: {path.name}')
            continue
        image_size = gray.shape[::-1]
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(object_points)
        imgpoints.append(corners)

    if len(objpoints) < 10:
        print(f'Найдено подходящих фото: {len(objpoints)}. Нужно минимум 10.')
        return

    error, matrix, distortion, _, _ = cv2.calibrateCamera(objpoints, imgpoints, image_size, None, None)
    np.savez(folder / 'camera.npz', matrix=matrix, distortion=distortion, image_size=image_size)
    result = (f'Количество фотографий: {len(objpoints)}\n'
              f'Размер кадра: {image_size[0]} x {image_size[1]}\n'
              f'Матрица камеры:\n{matrix}\n'
              f'Фокусное расстояние fx: {matrix[0, 0]:.2f} пикс.\n'
              f'Фокусное расстояние fy: {matrix[1, 1]:.2f} пикс.\n'
              f'Ошибка репроекции RMS: {error:.3f} пикс.\n')
    print(result)
    (folder / 'calibration_result.txt').write_text(result, encoding='utf-8')


if __name__ == '__main__':
    if 'calibrate' not in sys.argv:
        capture_photos()
    calibrate()
