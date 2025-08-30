import struct
import os

import numpy as np
import cv2

def load_mnist_idx_images(filename: str):
    with open(filename, 'rb') as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)

    return images

def crop_to_digit(img):
    rows = np.any(img > 0, axis=1)
    cols = np.any(img > 0, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = img[rmin:rmax+1, cmin:cmax+1]
    
    h, w = cropped.shape
    size = max(h, w)
    padded = np.zeros((size, size), dtype=np.uint8)
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    padded[y_offset:y_offset+h, x_offset:x_offset+w] = cropped
    
    return padded

def get_thresholded_images(images, size: int):
    thresholded_images = []
    for img in images:
        resized_image = cv2.resize(
            src=crop_to_digit(img), 
            dsize=(size, size), 
            interpolation=cv2.INTER_AREA
        )
        thresholded_image = cv2.adaptiveThreshold(
            src=resized_image, 
            maxValue=1.0, 
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            thresholdType=cv2.THRESH_BINARY, 
            blockSize=3, 
            C=0.0
        )

        thresholded_images.append(thresholded_image)

    return np.array(thresholded_images)

def save_idx3_ubyte(filename: str, images):
    num_images = images.shape[0]
    rows = images.shape[1]
    cols = images.shape[2]

    with open(filename, 'wb') as f:
        f.write(struct.pack(">IIII", 2051, num_images, rows, cols)) # 2051 = magic number for images
        f.write(images.tobytes())

def main():
    train_images = load_mnist_idx_images("./mnist/train-images.idx3-ubyte")
    test_images = load_mnist_idx_images("./mnist/t10k-images.idx3-ubyte")

    thresholded_train_images = get_thresholded_images(train_images, size=8)
    thresholded_test_images = get_thresholded_images(test_images, size=8)

    os.makedirs("./output", exist_ok=True)

    to_ubyte = lambda images: (images * 255).astype(np.uint8)

    save_idx3_ubyte("./output/train-images_8x8.idx3-ubyte", to_ubyte(thresholded_train_images))
    save_idx3_ubyte("./output/t10k-images_8x8.idx3-ubyte", to_ubyte(thresholded_test_images))

if __name__ == '__main__':
    main()