import cv2
import numpy as np
from project.config import *

def warp_board(frame, corners, size=BOARD_SIZE, offset=ARUCO_OFFSET):
    image_corners = np.array([c[0][0] for c in corners], dtype="float32")

    ideal_corners = np.array([
        [-offset, -offset],
        [size + offset, -offset],
        [size + offset, size + offset],
        [-offset, size + offset]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(image_corners, ideal_corners)
    board_img = cv2.warpPerspective(frame, matrix, (size, size))

    return board_img