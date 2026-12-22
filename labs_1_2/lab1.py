from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

folder = Path(__file__).parent
image = cv2.imread(str(folder / 'brad.png'))

blurred = cv2.GaussianBlur(image, (5, 5), 0)

kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])
sharpened_kernel = cv2.filter2D(image, -1, kernel)
sharpened = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

edges = cv2.Sobel(image, cv2.CV_64F, 1, 1, ksize=5)
edges = cv2.convertScaleAbs(edges)

combined = cv2.addWeighted(blurred, 0.6, edges, 0.4, 0)
combined = cv2.addWeighted(combined, 0.4, sharpened, 0.6, 0)

images = [image, blurred, edges, sharpened_kernel, sharpened, combined]
titles = ['Оригинальное изображение', 'Размытие по Гауссу', 'Выделение границ',
          'Резкость (свёртка)', 'Маска нерезкости', 'Комбинация изображений']

plt.figure(figsize=(12, 9))
for i in range(len(images)):
    plt.subplot(2, 3, i + 1)
    plt.title(titles[i])
    plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
    plt.axis('off')

plt.tight_layout()
plt.savefig(folder / 'lab1_result.png', dpi=150)
plt.show()
