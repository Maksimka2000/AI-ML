# Program 3 – Object Tracking in a Video (6 points)


import cv2 as cv
import numpy as np  # Importing numpy library for numerical computations
from matplotlib import pyplot  # Importing pyplot module from matplotlib for plotting


#    - Load `photo_3_query.jpg` and `video_3_train.mp4`.
img1 = cv.imread("photo_3_train.jpg", cv.IMREAD_GRAYSCALE) # queryImage
cap = cv.VideoCapture('video_3_query.mp4')



#    - Perform feature matching with homography to identify the object in the video.(2 points)
# a condition that at least 10 matches are to be there to find the object,
# otherwise simply show a message saying not enough matches are present.
# Initiate SIFT detector
sift = cv.SIFT_create()
# find the keypoints and descriptors with SIFT
kp1, des1 = sift.detectAndCompute(img1,None)
# kp2, des2 = sift.detectAndCompute(img2,None)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
search_params = dict(checks = 50)
flann = cv.FlannBasedMatcher(index_params, search_params)
# matches = flann.knnMatch(des1,des2,k=2)





# find SIFT features in images
# apply the ratio test to find the best matches.
MIN_MATCH_COUNT = 10



if (cap.isOpened()== False):
    print("Error opening video file")

while cap.isOpened():
    cv.startWindowThread()
    ret, frame = cap.read()
    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    # -------------- Perform feature matching with homography to identify the object in the video (2 points)
    kp2, des2 = sift.detectAndCompute(frame_gray , None)

    matches = flann.knnMatch(des1,des2,k=2)


    # store all the good matches as per Lowe's ratio test.
    good = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good.append(m)


    # If enough matches are found,
    # we extract the locations of matched keypoints in both the images.
    # They are passed to find the perspective transformation by findHomography.
    # Once we get this 3x3 transformation matrix,
    # we use it to transform the corners of queryImage to corresponding points in trainImage.

    if len(good)>MIN_MATCH_COUNT:
        src_pts = np.float32([ kp1[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
        dst_pts = np.float32([ kp2[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
        # Compute Homography
        M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC,5.0)

        matchesMask = mask.ravel().tolist()
        h,w = img1.shape
        pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
        dst = cv.perspectiveTransform(pts,M)

        # # Draw a RECTANGLE
        # x, y, w, h = cv.boundingRect(dst)  # find straight bounding box
        # cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        # # Green rectangle around the detected object

        frame = cv.polylines(frame, [np.int32(dst)], True, (255, 0, 0), 3, cv.LINE_AA)    # Track the object throughout the video and draw a rectangle around it to indicate its position (4 points)

    else:
        print( "Not enough matches are found - {}/{}".format(len(good), MIN_MATCH_COUNT) )
        matchesMask = None

    # draw our inliers (if successfully found the object) or matching keypoints (if failed)
    draw_params = dict(matchColor=(0, 255, 0),  # draw matches in green color
                       singlePointColor=None,
                       matchesMask=matchesMask,  # draw only inliers
                       flags=2)
    frame = cv.drawMatches(img1, kp1, frame, kp2, good, None, **draw_params)
    cv.imshow('frame, click q to quit', frame)

    if cv.waitKey(1) == ord('q'):
        break

cap.release()
cv.destroyAllWindows()










