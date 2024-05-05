
# Program 1 – Feature Detection on a Single Image (4 points)

import cv2 as cv
import numpy as np  # Importing numpy library for numerical computations
from matplotlib import pyplot  # Importing pyplot module from matplotlib for plotting


# Custom function for showing the image because(cv2.imshow() is not working on MacOS)
def print_image(image, title=""):
    """
   Print image on matplotlib canvas

   :param np.ndarray image: Array representing the image
   """
    # Convert BGR to RGB for proper visualization
    image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    pixels = np.array(image)
    pyplot.imshow(pixels)
    pyplot.title(title)
    pyplot.show()



#  - Load `photo_1.jpg`.
# Convert to grayscale and  Load the image
img = cv.imread('photo_1.jpg')
gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)


# gray = np.float32(gray)
# block_size = 2    # Neighborhood size
# ksize = 3         # Aperture parameter for Sobel operator
# k = 0.04          # Harris detector free parameter
# dst = cv.cornerHarris(gray, block_size, ksize, k)
# dst = cv.dilate(dst,None)
# #result is dilated for marking the corners, dst - score map with the height and width of the image
# #
# # Threshold for an optimal value - below 0.2 - it may vary depending on the image.
# Threshold=0.01
# img[dst>Threshold*dst.max()]=[0,255,0]
# print_image(img, 'dst')

# # - Detect and display the 4 strongest corners using Harris Corner Detection. (2 points)
corners = cv.goodFeaturesToTrack(gray,maxCorners = 4, qualityLevel=0.01,minDistance=10,useHarrisDetector=True,k=0.04)
corners = np.intp(corners)
print(corners[0].ravel())
for i in corners:
    x,y = i.ravel()
    #ravel return a contiguous flattened array.
    cv.circle(img,(x,y),10,255,-1)
print_image(img, "corners")





# - Detect and display key points using the SIFT (Scale-Invariant Feature Transform) method. (2 points)
img = cv.imread('photo_1.jpg')
gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
sift = cv.SIFT_create()

#sift.detect() function finds the keypoint in the images.
kp = sift.detect(gray,None)

kp, des = sift.detectAndCompute(gray,None)

"""
A flag, cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS, will draw a circle with size of keypoint and it will even show its orientation
"""
# img=cv.drawKeypoints(gray,kp,img)
img=cv.drawKeypoints(gray,kp,img,flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

img_res = cv.resize(img, (0, 0), fx = 0.7, fy = 0.7)
print_image(img_res, "sift_keypoints")



