# %% 1. Import necessary libraries: OpenCV (cv2), NumPy, and sys (1 point).
import cv2  # Importing OpenCV library
import sys  # Importing sys module for system-specific parameters and functions
import numpy as np  # Importing numpy library for numerical computations
from matplotlib import pyplot  # Importing pyplot module from matplotlib for plotting

# %%
# Custom function for showing the image because(cv2.imshow() is not working on MacOS)
def print_image(image, title=""):
    """
   Print image on matplotlib canvas

   :param np.ndarray image: Array representing the image
   """
    # Convert BGR to RGB for proper visualization
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = np.array(image)
    pyplot.imshow(pixels)
    pyplot.title(title)
    pyplot.show()


# %% 2. Load the image: Upload *red_ball.jpg* (1 point).
# Read the image
img = cv2.imread("red_ball.jpg")
if img is None:
    # 3. Verify image loading: Implement a condition to ensure the image loads correctly (e.g., using `sys.exit()` for error handling) (1 point).
    sys.exit("Could not read the image.")  # Exit if image not found
print_image(img)

# %% 4. Convert to HSV color space: Transform the image from RGB to HSV format (1 point).
# Convert the image to HSV color space
img_hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
#
h,s,v=cv2.split(img_hsv)
hsv_img = cv2.merge(( h , s , v ))
print_image(hsv_img, "hsv_img no converts")

# %% 5. Define color boundaries: Set appropriate HSV thresholds to detect the red ball (1 point).
# Define lower and upper bounds for Red color
# Lower mask (0-10)
lower_red_1 = np.array([0, 120, 70])
upper_red_1 = np.array([10, 255, 255])

mask0 = cv2.inRange(img_hsv, lower_red_1, upper_red_1)
#
# Upper mask (170-180)
lower_red_2 = np.array([170, 120, 70])
upper_red_2 = np.array([180, 255, 255])
# Find the colors within the boundaries
mask1 = cv2.inRange(img_hsv, lower_red_2, upper_red_2)

# 6. Create a mask: Apply the color filter to isolate red regions in the image (1 point).
# Find the colors within the boundaries
# Join masks
mask = cv2.bitwise_or(mask0, mask1);
# Display the mask
print_image(mask, "mask")
#
# # %%
# Remove unnecessary noise from the mask
# 7. Remove noise: Use morphological operations to refine the mask (1 point).
# Define kernel size
kernel = np.ones((7, 7), np.uint8)  # Create a 7x7 8-bit integer matrix
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1) # Remove unnecessary black noises from the white region
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)   # Remove white noise from the black region of the mask
print_image(mask, "mask after removing noises")

# %% 8. Detect contours: Identify contours in the processed mask and draw them on the original image (1 point).
# Segment only the detected region
segmented_img = cv2.bitwise_and(img, img, mask=mask)
print_image(segmented_img, "segmented_img")

# %%
# convert image to grayscale image and to binary image
gray_image = cv2.cvtColor(segmented_img, cv2.COLOR_BGR2GRAY)
print_image(gray_image, "gray image")


ret, thresh = cv2.threshold(gray_image,35,254,0)
print_image(thresh, "thresh")

# %%
# Calculate moments of the binary image
M = cv2.moments(thresh)
print(M)

# %% 9. Find the centroid: Calculate the center of gravity of the ball and mark it with a small circle (1 point).
# Calculate x, y coordinate of center
cX = int(M["m10"] / M["m00"])
cY = int(M["m01"] / M["m00"])
#
# %% 10. Label the ball: Overlay the text "Red Ball" near the detected centroid (1 point).
# Put text and highlight the center
cv2.circle(img, (cX, cY), 5, (255, 255, 255), -1)
cv2.putText(img, "red ball", (cX - 25, cY - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
print_image(img, "lable the ball put text and circle ")
#
# %%
# Find contours from the mask
contours, hierarchy = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# Draw contour on image
output = cv2.drawContours(img, contours, -1, (0, 0, 255), 3)
print_image(output, "output")
