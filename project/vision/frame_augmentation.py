import chess
import cv2
import numpy as np

from project.vision.detect_aruco import get_square_size


class AugmentFrame:
    def __init__(self, ema_alpha=0.3):
        self.blue_corners = None
        self.green_corners = None
        self.ema_alpha = ema_alpha

    def reset_ema(self):
        self.blue_corners = None
        self.green_corners = None

    def draw(self, frame, points, color):
        img_copy = frame.copy()
        overlay = img_copy.copy()

        pt1 = tuple(points[0][0].astype(int))
        pt2 = tuple(points[1][0].astype(int))
        cv2.rectangle(overlay, pt1, pt2, color, thickness=-1)

        alpha = 0.6
        return cv2.addWeighted(overlay, alpha, img_copy, 1.0 - alpha, 0)

    def get_transformed_points(self, square: chess.Square, matrix, square_size):
        file = chess.square_file(square)
        rank = chess.square_rank(square)

        x1 = file * square_size
        y1 = (7 - rank) * square_size
        x2 = x1 + square_size
        y2 = y1 + square_size

        points = np.array([[[x1, y1]], [[x2, y2]]], dtype="float32")
        return cv2.perspectiveTransform(points, matrix)

    def highlight_move(self, frame, move: chess.Move, corners, size=800):
        matrix, square_size = get_square_size(corners, size, 8)

        new_blue = self.get_transformed_points(move.from_square, matrix, square_size)
        new_green = self.get_transformed_points(move.to_square, matrix, square_size)

        if self.blue_corners is None:
            self.blue_corners = new_blue
            self.green_corners = new_green
        else:
            self.blue_corners = self.ema_alpha * new_blue + (1.0 - self.ema_alpha) * self.blue_corners
            self.green_corners = self.ema_alpha * new_green + (1.0 - self.ema_alpha) * self.green_corners

        frame = self.draw(frame, self.blue_corners, (50, 100, 255))
        frame = self.draw(frame, self.green_corners, (50, 255, 100))

        return frame