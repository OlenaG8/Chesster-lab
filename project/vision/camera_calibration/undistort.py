import cv2
import numpy as np

DIM = (640, 480)
K1 = np.array(
    [[553.9555809655991, 0.0, 324.45444681034996], [0.0, 554.3429069436585, 228.2748270642295], [0.0, 0.0, 1.0]])
D1 = np.array(
    [[-0.4467195274935519, 0.261307133907364, 0.0016875833637850534, 0.00035716928490734236, -0.07570453491224562]])

K2 = np.array(
    [[551.1560029404905, 0.0, 360.8064089147551], [0.0, 552.0301499038216, 265.9019319371812], [0.0, 0.0, 1.0]])
D2 = np.array(
    [[-0.4483986817696431, 0.2684104960562383, 2.3284080912077103e-05, 5.902916735538078e-05, -0.10662990298229139]])

K3 = np.array(
    [[560.4755226227743, 0.0, 347.2468947126868], [0.0, 561.1200561266479, 255.51966314397535], [0.0, 0.0, 1.0]])
D3 = np.array(
    [[-0.4581273501714711, 0.3193547449502677, 0.001235354108499327, -0.00046584418047609694, -0.15747309264355303]])


def getDistortionMaps(cam_index, alpha=0):
    cameras = {
        3: (K1, D1),
        4: (K2, D2),
        5: (K3, D3)
    }

    if cam_index not in cameras:
        return None

    K, D = cameras[cam_index]

    new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, DIM, alpha, DIM, centerPrincipalPoint=True)
    map1, map2 = cv2.initUndistortRectifyMap(K, D, np.eye(3), new_K, DIM, cv2.CV_16SC2)

    return map1, map2


def main():
    cap = cv2.VideoCapture(3)
    map1, map2 = cv2.initUndistortRectifyMap(K1, D1, np.eye(3), K1, DIM, cv2.CV_16SC2)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        undistorted_frame = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        cv2.imshow("Camera - original", frame)
        cv2.imshow("Camera - undistorted", undistorted_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()