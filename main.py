import cv2
import os
from cvzone.HandTrackingModule import HandDetector


#variables

width, height = 980, 720
folderPath = "images"

# camera setup 
cap = cv2.VideoCapture(0)
cap.set(3,width)    
cap.set(4,height)


# get the list of presentation images

pathImages = sorted(os.listdir(folderPath), key=len)
# print(pathImages)



#variables 
imgNumber = 1
hs , ws = int(120*1), int(213*1)
gestureThreshold = 300
buttonPressed = False
buttonCounter = 0
buttonDelay = 30


# Hand Detector
detector = HandDetector(detectionCon=0.8, maxHands=1)
while True:
    #import images
    success, img = cap.read()
    img = cv2.flip(img,1)  # it helps to make the recognition moving in the same direction in the mirror image as we move in the direction in the real image.
    pathFullImage = os.path.join(folderPath, pathImages[imgNumber])
    imgCurrent = cv2.imread(pathFullImage)


    #finding hand
    hands, img = detector.findHands(img)   # (img, flipType=False)  fliptype makes the recognition correction according to real image.

    cv2.line(img,(0, gestureThreshold), (width, gestureThreshold), (0,255,0), 10)  # a horizontal line between the detection so that we can easily segregate the hand and face above the line with helps to detect correctly.

    if hands and buttonPressed is False:
        hand = hands[0]
        fingers = detector.fingersUp(hand)
        cx, cy = hand['center']   #getting the centre 
        # print(fingers)

        # lmlist = hand['lmlist']  # landmark list
        # indexFinger = lmlist[8][0], lmlist[8][1]
        #     # point number 8 is basically the index finger and we want to get the value number 0 and the value number 1.

        if cy <= gestureThreshold: # if hand is at the height of the face

            # gesture number one - Left
            if fingers == [1,0,0,0,0]:
                print('Left')
                if imgNumber > 0:
                    buttonPressed = True
                    imgNumber -= 1

            # gesture 2 - Right
            if fingers == [0,0,0,0,1]:
                print('Right')
                if imgNumber < len(pathImages)-1:
                    buttonPressed = True
                    imgNumber += 1

        # gesture 3- show pointer
        # if fingers == [0,1,1,0,0]:
        #     cv2.circle(imgCurrent, indexFinger, 12, (0, 0, 255), cv2.FILLED)           # a big value 12 is radius and (0,0,255) is colour red.

    # button pressed iterations

    if buttonPressed:
        buttonCounter += 1
        if buttonCounter > buttonDelay:
            buttonCounter = 0
            buttonPressed = False

    #adding web cam img on the slides
    imgSmall= cv2.resize(img, (ws, hs))
    h , w, _ = imgCurrent.shape
    imgCurrent[0:hs,w-ws:w] = imgSmall





    cv2.imshow("image",img)
    cv2.imshow("images",imgCurrent)


    key = cv2.waitKey(1)
    if key == ord('q'):
        break