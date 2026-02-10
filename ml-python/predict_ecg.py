import sys
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 128
MODEL_PATH = "ecg_cnn_model.h5"
IMAGE_PATH = sys.argv[1]   # image path from Java

model = tf.keras.models.load_model(MODEL_PATH)

img = cv2.imread(IMAGE_PATH)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)[0][0]

if prediction > 0.5:
    print("ABNORMAL")
else:
    print("NORMAL")
