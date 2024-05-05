import cv2 as cv
import numpy as np  # Importing numpy library for numerical computations
from matplotlib import pyplot  # Importing pyplot module from matplotlib for plotting


# Custom function for showing the image because(cv2.imshow() is not working on MacOS)
def print_image(image, title=""):
    # Convert BGR to RGB for proper visualization
    image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    pixels = np.array(image)
    pyplot.imshow(pixels)
    pyplot.title(title)
    pyplot.show()

# Write a program that analyzes an image of a tray containing coins and performs the following tasks. Your program should work on `tray8.jpg` and be fine-tuned to also process `tray3.jpg` and `tray7.jpg`.
# 1. Detect the tray:
#    1.1 Identify and extract the contour of the tray. (4 points)
#

# import image, blur it, and convert to grayscale colorspace
# imgOriginal = cv.imread('tray8.jpg', cv.IMREAD_COLOR)
imgOriginal = cv.imread('tray3.jpg', cv.IMREAD_COLOR)
# imgOriginal = cv.imread('tray7.jpg', cv.IMREAD_COLOR)
print_image(imgOriginal, "orig")
imgBlur = cv.medianBlur(imgOriginal, 17)
print_image(imgBlur, "blur")
imgGray = cv.cvtColor(imgBlur, cv.COLOR_BGR2GRAY)
print_image(imgGray, "Gray")

# get binary lvl photo and contours
ret, thresh = cv.threshold(imgGray, 100, 255, 0)
print_image(thresh, "thresh")
#  ret is
print("ret: ", ret)
contours, hierarchy = cv.findContours(thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
print("contours: ", contours)
print("hierarcy", hierarchy)
# countours is
# hierarchy is


# find contour of the TRAY - it is contour with the biggest area - using for loop and if condition
imax=0
areamax=0
for i in range(len(contours)):
   if cv.contourArea(contours[i]) > areamax:
       imax = i
       areamax = cv.contourArea(contours[i])
tray = contours[imax]
area = cv.contourArea(tray)
imgContour = imgOriginal.copy()
cv.drawContours(imgContour, [tray], 0, (255, 5, 0), 3)
print_image(imgContour, "Contours")


# 1.2. Calculate the area enclosed by the tray's contour. (2 points)
imgContour = cv.putText(imgContour, "Area = " + str(areamax), (50, 250), fontFace=cv.FONT_HERSHEY_DUPLEX, fontScale=1.0, color=(255, 0, 0), thickness=1)
imgRes = cv.resize(imgContour, (0, 0), fx=0.8, fy=0.8)
print_image(imgRes, "with Area")


# 2. Detect the coins:
#    2.1. Use the Hough Transform to detect as many coins as possible. (4 points)

# find circles
imgOrig2 = cv.imread('tray8.jpg', 0)
print_image(imgOrig2, "orig image for the coin detections ")
imgBlur2 = cv.medianBlur(imgOrig2, 5)
print_image(imgBlur2, "imgBlur2 for the coin detections")
cimg = cv.cvtColor(imgBlur2,cv.COLOR_GRAY2BGR)

#The function finds circles in a grayscale image using a modification of the Hough transform.
# circles = cv.HoughCircles(imgBlur2, method=cv.HOUGH_GRADIENT, dp=1, minDist=20, param1=50, param2=30, minRadius=0, maxRadius=100)
# circles = cv.HoughCircles(imgBlur2,cv.HOUGH_GRADIENT,1,100, param1=200,param2=60,minRadius=0,maxRadius=0)
# circles = cv.HoughCircles(imgBlur2,cv.HOUGH_GRADIENT,1,20, param1=50,param2=41,minRadius=0,maxRadius=100)
circles = cv.HoughCircles(imgBlur2,cv.HOUGH_GRADIENT,1,20, param1=50,param2=41,minRadius=0,maxRadius=100)
circles = np.uint16(np.around(circles))

# draw circles
for i in circles[0,:]:

    if cv.pointPolygonTest(tray, (i[0], i[1]), False) > -1:
        # draw the outer circle
        cv.circle(cimg,(i[0],i[1]),i[2],(0,255,0),2)
        # draw the center of the circle
        cv.circle(cimg,(i[0],i[1]),2,(0,0,255),3)
    else:
        # draw the outer circle
        cv.circle(cimg, (i[0], i[1]), i[2], (0, 0, 255), 2)
        # draw the center of the circle
        cv.circle(cimg, (i[0], i[1]), 2, (255, 0, 0), 3)
print_image(cimg, "circles")


# 3. Classify and count the coins:
#    - Count the number of big coins inside the tray. (1 point)
#    - Count the number of small coins inside the tray. (1 point)
#    - Count the number of big coins outside the tray. (1 point)
#    - Count the number of small coins outside the tray. (1 point)
BigCoinInTray=0
SmallCoinInTray=0
BigCoinOutTray=0
SmallCoinOutTray=0
for i in circles[0,:]:
    print( f'coin: ', i[2])
    # Check if the coin center is inside the tray useing pointPolygonTest
    if cv.pointPolygonTest(tray, (i[0], i[1]), False) > -1:  # if 1 is inside
        if i[2] > 31:  # if  coin radius is greater than 40 it is a big coin
            BigCoinInTray += 1
        else:  # small
            SmallCoinInTray += 1
    else:  # If the coin is outside the tray so poinPolygonTest gives us -1
        if i[2] > 31:  #
            BigCoinOutTray += 1
        else:  # small
            SmallCoinOutTray += 1

imgCoin = imgOriginal
imgCoin = cv.putText(imgCoin,"BigCoinInTray = "+str(BigCoinInTray), (50,50),fontFace=cv.FONT_HERSHEY_DUPLEX, fontScale=1.0, color=(255,0,0), thickness=1)
imgCoin = cv.putText(imgCoin,"BigCoinOutTray = "+str(BigCoinOutTray), (50,100),fontFace=cv.FONT_HERSHEY_DUPLEX, fontScale=1.0, color=(255,0,0), thickness=1)
imgCoin = cv.putText(imgCoin,"SmallCoinInTray = "+str(SmallCoinInTray), (50,150),fontFace=cv.FONT_HERSHEY_DUPLEX, fontScale=1.0, color=(255,0,0), thickness=1)
imgCoin = cv.putText(imgCoin,"SmallCoinOutTray = "+str(SmallCoinOutTray), (50,200),fontFace=cv.FONT_HERSHEY_DUPLEX, fontScale=1.0, color=(255,0,0), thickness=1)
imgCoin = cv.putText(imgCoin,"Area = "+str(areamax), (50,250),fontFace=cv.FONT_HERSHEY_DUPLEX, fontScale=1.0, color=(255,0,0), thickness=1)
imgRes = cv.resize(imgCoin, (0,0), fx=0.8, fy=0.8)
print_image(imgRes, "result final")
