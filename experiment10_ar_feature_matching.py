import cv2
import matplotlib.pyplot as plt
import os

image_path = "ar-pipe.png"

if not os.path.exists(image_path):
    print("Image not found")
    exit()

img = cv2.imread(image_path)

if img is None:
    print("Could not load image")
    exit()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(16, 10))

plt.imshow(img_rgb)

plt.title("Augmented Reality - Feature Matching Pipeline")

plt.axis("off")

plt.show()
