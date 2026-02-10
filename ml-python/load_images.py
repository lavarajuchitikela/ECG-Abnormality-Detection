import os
import cv2
import numpy as np

DATASET_PATH = "dataset"
IMG_SIZE = 224

data = []
labels = []

for label_name in ["Normal", "Abnormal"]:
    folder_path = os.path.join(DATASET_PATH, label_name)
    label = 0 if label_name == "Normal" else 1

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        data.append(img)
        labels.append(label)

print("Total images loaded:", len(data))
print("Total labels:", len(labels))

import matplotlib.pyplot as plt

plt.imshow(data[0])
plt.title("Sample ECG Image")
plt.axis("off")
plt.show()

