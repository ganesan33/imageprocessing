import cv2
import numpy as np
from matplotlib import pyplot as plt


def generate_stereo_images():
    height, width = 480, 640

    left_img = np.ones((height, width), dtype=np.uint8) * 150

    square_size = 40

    for i in range(0, height, square_size):
        for j in range(0, width, square_size):
            if (i // square_size + j // square_size) % 2 == 0:
                left_img[i:i + square_size, j:j + square_size] = 100

    cv2.circle(left_img, (150, 150), 60, 255, -1)

    right_img = np.ones((height, width), dtype=np.uint8) * 150

    for i in range(0, height, square_size):
        for j in range(0, width, square_size):
            if (i // square_size + j // square_size) % 2 == 0:
                right_img[i:i + square_size, j:j + square_size] = 100

    cv2.circle(right_img, (130, 150), 60, 255, -1)

    return left_img, right_img


def compute_depth(left_img, right_img):
    stereo = cv2.StereoBM_create(numDisparities=16 * 5, blockSize=15)

    disparity = stereo.compute(left_img, right_img)

    baseline = 120
    focal_length = 400

    disparity = np.float32(disparity)

    disparity[disparity <= 0] = 0.1

    depth = (baseline * focal_length) / (disparity + 1e-5)

    return disparity, depth


left_img, right_img = generate_stereo_images()

disparity, depth = compute_depth(left_img, right_img)

plt.imshow(disparity, cmap="gray")
plt.title("Disparity Map")
plt.show()
