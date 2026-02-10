import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

# -------------------
# CONFIG
# -------------------
DATASET_PATH = "dataset"
IMG_SIZE = 128
EPOCHS = 10
BATCH_SIZE = 8
# -------------------
# LOAD DATA
# -------------------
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
        img = img / 255.0   # normalization

        data.append(img)
        labels.append(label)

data = np.array(data)
labels = np.array(labels)

print("Total images:", data.shape)
print("Total labels:", labels.shape)
print("Images loaded into memory")


# -------------------
# TRAIN-TEST SPLIT
# -------------------
print("Starting model training...")

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# -------------------
# CNN MODEL
# -------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -------------------
# TRAIN MODEL
# -------------------
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    verbose=1
)

# -------------------
# SAVE MODEL
# -------------------
model.save("ecg_cnn_model.h5")
print("Model saved as ecg_cnn_model.h5")
