from pathlib import Path
import csv
import time

import cv2
import numpy as np

folder = Path(__file__).parent
marker_size = 0.080  # Сторона чёрного квадрата в метрах (80 мм)
distances = [0.297, 0.420, 0.507, 0.594, 0.717]  # Расстояния по сторонам листа А4

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
half = marker_size / 2
object_points = np.array([[-half, half, 0], [half, half, 0],
                          [half, -half, 0], [-half, -half, 0]], dtype=np.float32)


def detect_distance(frame, matrix, distortion):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None

    # Если в кадре несколько маркеров, берём самый большой.
    index = max(range(len(corners)), key=lambda i: cv2.contourArea(corners[i]))
    image_points = corners[index].reshape(4, 2)
    found, rvec, tvec = cv2.solvePnP(object_points, image_points, matrix, distortion,
                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not found or tvec[2, 0] <= 0:
        return None
    cv2.aruco.drawDetectedMarkers(frame, [corners[index]], ids[index:index + 1])
    return float(np.linalg.norm(tvec))


def main():
    if not (folder / 'camera.npz').exists():
        print('Сначала выполни лабораторную №4.')
        return

    calibration = np.load(folder / 'camera.npz')
    matrix = calibration['matrix']
    distortion = calibration['distortion']
    width, height = calibration['image_size']

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Не удалось открыть камеру')
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    photos = folder / 'marker_photos'
    photos.mkdir(exist_ok=True)
    rows = []
    status = ''
    status_until = 0
    cv2.namedWindow('ArUco distance', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('ArUco distance', 960, 540)

    while len(rows) < len(distances):
        ret, frame = cap.read()
        if not ret:
            break
        if (frame.shape[1], frame.shape[0]) != (width, height):
            print('Размер кадра отличается от калибровочного. Используй ту же камеру и разрешение.')
            break

        real = distances[len(rows)]
        preview = frame.copy()
        distance = detect_distance(preview, matrix, distortion)
        text = f'Target: {real:.3f} m | ' + (f'ArUco: {distance:.3f} m' if distance is not None else 'Marker not found')
        cv2.rectangle(preview, (0, 0), (preview.shape[1], 100), (0, 0, 0), -1)
        cv2.putText(preview, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        message = status if time.monotonic() < status_until else 'SPACE or S - save | Q or ESC - finish'
        cv2.putText(preview, message, (12, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow('ArUco distance', preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        if key in (ord('s'), ord('S'), 32):
            if distance is None:
                status = 'NOT SAVED: marker not found'
                print('Фото не сохранено: маркер не найден.', flush=True)
            else:
                number = len(rows) + 1
                cv2.imwrite(str(photos / f'marker_{number}.jpg'), frame)
                cv2.imwrite(str(photos / f'marker_{number}_result.jpg'), preview)
                rows.append([number, round(distance, 4), real, round(abs(distance - real), 4)])
                status = f'SAVED! Photo {number}'
                print(f'Фото {number}: ArUco = {distance:.3f} м, реальное = {real:.3f} м', flush=True)
            status_until = time.monotonic() + 2

    cap.release()
    cv2.destroyAllWindows()

    if rows:
        with open(folder / 'distances.csv', 'w', newline='', encoding='utf-8-sig') as file:
            writer = csv.writer(file, delimiter=';')
            writer.writerow(['Номер фото', 'Расстояние по ArUco, м', 'Реальное расстояние, м', 'Ошибка, м'])
            writer.writerows(rows)
        print(f'Сохранено измерений: {len(rows)} из {len(distances)}. Таблица: distances.csv')


if __name__ == '__main__':
    main()
