"""Preprocessing and feature extraction (HOG + HSV color histogram)."""
import cv2
import numpy as np
from skimage.feature import hog


def extract_features(img):
    """img: BGR image as read by cv2."""
    img = cv2.resize(img, (32, 32))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    shape = hog(gray, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    color = [cv2.calcHist([hsv], [c], None, [16], [0, 180 if c == 0 else 256]).ravel() / 1024
             for c in range(3)]
    return np.concatenate([shape, *color]).astype(np.float32)
