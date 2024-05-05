# Program 2 – Feature Matching Between Two Images (6 points)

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


#    - Load `photo_2_query.jpg` and `photo_2_train.jpg`.
img1 = cv.imread('photo_2_query.jpg')
img2 = cv.imread('photo_2_train.jpg')
img1m = cv.resize(img1, (0, 0), fx = 0.5, fy = 0.5)
img2m = cv.resize(img2, (0, 0), fx = 0.5, fy = 0.5)


#    - Perform feature matching between the two images.(2 points)
# Initiate SIFT detector
sift = cv.SIFT_create()
# find the keypoints and descriptors with SIFT
kp1, des1 = sift.detectAndCompute(img1m,None)
kp2, des2 = sift.detectAndCompute(img2m,None)
# Brute-Force matcher 'BFMatcher' is simple.
# It takes the descriptor of one feature in first set
# and is matched with all other features in second set using some distance calculation.
# And the closest one is returned.
# BFMatcher with default params
bf = cv.BFMatcher()
matches = bf.knnMatch(des1,des2,k=2)
# Apply ratio test
good = []
for m,n in matches:
    if m.distance < 0.75*n.distance:
        good.append([m])
# If the distance to the best match is less than 75% of the distance to the second-best match, the match is considered good.
# cv.drawMatchesKnn expects list of lists as matches.
img3a = cv.drawMatchesKnn(img1m,kp1,img2m,kp2,good,None,flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
print_image(img3a, "answer1")




#    - Use homography to align the images and draw matching lines between corresponding key points. (4 points)
#
# a condition that at least 10 matches are to be there to find the object,
# otherwise simply show a message saying not enough matches are present.
img1 = cv.imread("photo_2_query.jpg", cv.IMREAD_GRAYSCALE) # queryImage
img2 = cv.imread("photo_2_train.jpg", cv.IMREAD_GRAYSCALE) # trainImage
# Initiate SIFT detector
sift = cv.SIFT_create()
# find the keypoints and descriptors with SIFT
kp1, des1 = sift.detectAndCompute(img1,None)
kp2, des2 = sift.detectAndCompute(img2,None)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
search_params = dict(checks = 50)
flann = cv.FlannBasedMatcher(index_params, search_params)
matches = flann.knnMatch(des1,des2,k=2)
# store all the good matches as per Lowe's ratio test.
good = []
for m,n in matches:
    if m.distance < 0.7*n.distance:
        good.append(m)


# find SIFT features in images
# apply the ratio test to find the best matches.
MIN_MATCH_COUNT = 10
# If enough matches are found,
# we extract the locations of matched keypoints in both the images.
# They are passed to find the perspective transformation by findHomography.
# Once we get this 3x3 transformation matrix,
# we use it to transform the corners of queryImage to corresponding points in trainImage.

if len(good)>MIN_MATCH_COUNT:
    src_pts = np.float32([ kp1[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
    dst_pts = np.float32([ kp2[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
    M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC,5.0)
    matchesMask = mask.ravel().tolist()
    h,w = img1.shape
    pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
    dst = cv.perspectiveTransform(pts,M)
    img2 = cv.polylines(img2,[np.int32(dst)],True,255,3, cv.LINE_AA)
else:
    print( "Not enough matches are found - {}/{}".format(len(good), MIN_MATCH_COUNT) )
    matchesMask = None

#%%
# draw our inliers (if successfully found the object) or matching keypoints (if failed)
draw_params = dict(matchColor = (0,255,0), # draw matches in green color
                   singlePointColor = None,
                   matchesMask = matchesMask, # draw only inliers
                   flags = 2)
img3 = cv.drawMatches(img1,kp1,img2,kp2,good,None,**draw_params)
print_image(img3, "answer2")