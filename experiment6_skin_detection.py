import os
import numpy as np
import matplotlib.pyplot as plt
from imageio import imread

face_dir = r"C:/Users/MADHU/Downloads/SkinColor/FacePhoto"
mask_dir = r"C:/Users/MADHU/Downloads/SkinColor/GroundT_FacePhoto"


def load_images(image_folder, mask_folder):
    images = []
    masks = []
    names = []

    image_files = os.listdir(image_folder)
    mask_files = os.listdir(mask_folder)

    for img_file in image_files:
        name = os.path.splitext(img_file)[0]

        for mask_file in mask_files:
            mask_name = os.path.splitext(mask_file)[0]

            if name == mask_name:
                img_path = os.path.join(
                    image_folder,
                    img_file,
                )

                mask_path = os.path.join(
                    mask_folder,
                    mask_file,
                )

                image = imread(img_path)
                mask = imread(mask_path)

                images.append(image)
                masks.append(mask)
                names.append(img_file)

                break

    return images, masks, names


def extract_skin(image, mask):
    mask_rgb = mask[:, :, :3]

    skin_pixels = np.all(
        mask_rgb == [255, 255, 255],
        axis=-1,
    )

    skin_image = np.zeros_like(image)

    skin_image[skin_pixels] = image[skin_pixels]

    return skin_image, skin_pixels


images, masks, names = load_images(face_dir, mask_dir)

for i in range(len(images)):
    image = images[i]
    mask = masks[i]
    name = names[i]

    skin_image, skin_pixels = extract_skin(image, mask)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(image)
    plt.title("Original Image")

    plt.subplot(2, 2, 2)
    plt.imshow(mask)
    plt.title("Mask")

    plt.subplot(2, 2, 3)
    plt.imshow(skin_image)
    plt.title("Extracted Skin")

    plt.show()

    if i == 2:
        break
