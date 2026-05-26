# WORKSHOP--4-Coin-Detection-using-OpenCV-in-Python
# Aim

To detect objects in an image using OpenCV morphological operations and contour detection techniques in Python.

---

# Software Required

- Anaconda – Python 3.7  
- OpenCV  
- NumPy  
- Matplotlib  

---

# Algorithm

### Step 1:
Import the necessary packages.

### Step 2:
Read the input image.

### Step 3:
Convert the image into grayscale.

### Step 4:
Apply Gaussian Blur to remove noise.

### Step 5:
Create a structuring element (kernel).


## Program
```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return blurred

def detect_fractures(preprocessed, original):
    kernel = np.ones((5, 5), np.uint8)

    erosion = cv2.erode(preprocessed, kernel, iterations=1)
    dilation = cv2.dilate(erosion, kernel, iterations=1)

    edges = cv2.Canny(dilation, 50, 150)

    contours, _ = cv2.findContours(
        edges.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = original.copy()

    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

    return result

def present_results(original_image, processed_image):

    original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    processed_rgb = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(original_rgb)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Fracture Detected Image")
    plt.imshow(processed_rgb)
    plt.axis('off')

    plt.show()

# Main Execution
image_path = 'passport_photo.jpg'

image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found.")
else:
    preprocessed = preprocess_image(image)

    fracture_detected_image = detect_fractures(
        preprocessed,
        image
    )

    present_results(
        image,
        fracture_detected_image
    )
```
## output
<img width="1155" height="640" alt="image" src="https://github.com/user-attachments/assets/2aa6af9c-f4c1-4405-9f9f-006c4e3277ef" />

# Result
Thus the object detection using OpenCV in Python was successfully implemented using morphological operations, edge detection, and contour detection techniques.
