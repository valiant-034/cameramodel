# Hafiz Abdullah Muhammad
# BSAI23034
# CV Assignment 5
from utils import dehomogenize, homogenize, draw_epipolar, visualize_pcd
import numpy as np
import cv2
import os


def find_fundamental_matrix(shape, pts1, pts2):
    """
    Computes Fundamental Matrix F that relates points in two images by the:

        [u' v' 1] F [u v 1]^T = 0
        or
        l = F [u v 1]^T  -- the epipolar line for point [u v] in image 2
        [u' v' 1] F = l'   -- the epipolar line for point [u' v'] in image 1

    Where (u,v) and (u',v') are the 2D image coordinates of the left and
    the right images respectively.

    Inputs:
    - shape: Tuple containing shape of img1
    - pts1: Numpy array of shape (N,2) giving image coordinates in img1
    - pts2: Numpy array of shape (N,2) giving image coordinates in img2

    Returns:
    - F: Numpy array of shape (3,3) giving the fundamental matrix F
    """
    F = None
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    # Normalized 8-point algorithm (Hartley normalization)
    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)
    assert pts1.shape == pts2.shape and pts1.shape[1] == 2

    def normalize_points(pts):
        mean = np.mean(pts, axis=0)
        pts_c = pts - mean
        mean_dist = np.mean(np.sqrt(np.sum(pts_c**2, axis=1)) + 1e-12)
        s = np.sqrt(2.0) / mean_dist
        T = np.array([[s, 0, -s * mean[0]],
                      [0, s, -s * mean[1]],
                      [0, 0, 1]], dtype=float)
        pts_h = homogenize(pts)
        pts_n = (T @ pts_h.T).T
        return pts_n[:, :2], T

    pts1_n, T1 = normalize_points(pts1)
    pts2_n, T2 = normalize_points(pts2)

    N = pts1.shape[0]
    A = []
    for i in range(N):
        u1, v1 = pts1_n[i]
        u2, v2 = pts2_n[i]
        A.append([u2 * u1, u2 * v1, u2,
                  v2 * u1, v2 * v1, v2,
                  u1, v1, 1.0])
    A = np.asarray(A, dtype=float)

    # Solve Af = 0
    _, _, Vt = np.linalg.svd(A)
    f = Vt[-1]
    F_n = f.reshape(3, 3)

    # Enforce rank-2 constraint
    U, S, Vt = np.linalg.svd(F_n)
    S[-1] = 0.0
    F_n = U @ np.diag(S) @ Vt

    # Denormalize
    F = T2.T @ F_n @ T1
    # Scale for stability
    F = F / F[-1, -1] if np.abs(F[-1, -1]) > 1e-12 else F
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return F


def compute_epipoles(F):
    """
    Given a Fundamental Matrix F, return the epipoles represented in
    homogeneous coordinates.

    Check: e2@F and F@e1 should be close to [0,0,0]

    Inputs:
    - F: the fundamental matrix

    Return:
    - e1: the epipole for image 1 in homogeneous coordinates
    - e2: the epipole for image 2 in homogeneous coordinates
    """
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    # e1 is the right null space of F (F e1 = 0); e2 is the left null (e2^T F = 0)
    U, S, Vt = np.linalg.svd(F)
    e1 = Vt[-1]
    e2 = U[:, -1]
    # Normalize to make homogeneous scale consistent
    if np.abs(e1[-1]) > 1e-12:
        e1 = e1 / e1[-1]
    if np.abs(e2[-1]) > 1e-12:
        e2 = e2 / e2[-1]
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return e1, e2


def find_triangulation(K1, K2, F, pts1, pts2):
    """
    Extracts 3D points from 2D points and camera matrices. Let X be a
    point in 3D in homogeneous coordinates. For two cameras, we have

        p1 === M1 X
        p2 === M2 X

    Triangulation is to solve for X given p1, p2, M1, M2.

    Inputs:
    - K1: Numpy array of shape (3,3) giving camera instrinsic matrix for img1
    - K2: Numpy array of shape (3,3) giving camera instrinsic matrix for img2
    - F: Numpy array of shape (3,3) giving the fundamental matrix F
    - pts1: Numpy array of shape (N,2) giving image coordinates in img1
    - pts2: Numpy array of shape (N,2) giving image coordinates in img2

    Returns:
    - pcd: Numpy array of shape (N,4) giving the homogeneous 3D point cloud
      data
    """
    pcd = None
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    # Compute Essential matrix
    K1 = np.asarray(K1, dtype=float)
    K2 = np.asarray(K2, dtype=float)
    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)

    E = K2.T @ F @ K1
    U, S, Vt = np.linalg.svd(E)
    # Enforce rank-2 with equal singular values
    s = (S[0] + S[1]) / 2.0
    E = U @ np.diag([s, s, 0.0]) @ Vt

    # Possible rotations/translations
    W = np.array([[0, -1, 0],
                  [1, 0, 0],
                  [0, 0, 1]], dtype=float)

    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U @ Vt) < 0:
        Vt = -Vt

    R_candidates = [U @ W @ Vt, U @ W.T @ Vt]
    t_candidates = [U[:, 2], -U[:, 2]]

    # Ensure rotations are proper (det=+1)
    R_candidates = [R if np.linalg.det(R) > 0 else -R for R in R_candidates]

    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])

    best_count = -1
    best_pcd = None

    for R in R_candidates:
        for t in t_candidates:
            P2 = K2 @ np.hstack([R, t.reshape(3, 1)])
            # Triangulate
            X_h = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)  # 4xN
            X_h = X_h.T  # Nx4
            # Cheirality check: Z in cam1 > 0 and Z in cam2 > 0
            X = dehomogenize(X_h)  # Nx3 in cam1 frame
            Z1 = X[:, 2]
            X2 = (R @ X.T + t.reshape(3, 1)).T
            Z2 = X2[:, 2]
            count = np.sum((Z1 > 0) & (Z2 > 0))
            if count > best_count:
                best_count = count
                best_pcd = X_h

    pcd = best_pcd
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return pcd


if __name__ == '__main__':

    # You can run it on one or all the examples
    # Support both dataset layouts: "task23" and "data/task23"
    data_root = "task23" if os.path.exists("task23") else os.path.join("data", "task23")
    names = os.listdir(data_root)
    output = "results/"

    if not os.path.exists(output):
        os.mkdir(output)

    for name in names:
        print(name)

        # load the information
        img1 = cv2.imread(os.path.join(data_root, name, "im1.png"))
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2 = cv2.imread(os.path.join(data_root, name, "im2.png"))
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        data = np.load(os.path.join(data_root, name, "data.npz"))
        pts1 = data['pts1'].astype(float)
        pts2 = data['pts2'].astype(float)
        K1 = data['K1']
        K2 = data['K2']
        shape = img1.shape

        # you can check against this
        # FCheck, _ = cv2.findFundamentalMat(pts1, pts2, cv2.FM_8POINT)

        #######################################################################
        # TODO: Your code here                                                #
        #######################################################################
        # 1) Compute Fundamental Matrix
        F = find_fundamental_matrix(shape, pts1, pts2)

        # 2) Compute and visualize epipolar geometry
        e1, e2 = compute_epipoles(F)
        epi_out = os.path.join(output, f"{name}_epipolar.png")
        draw_epipolar(img1, img2, F, pts1, pts2, epi1=e1, epi2=e2, filename=epi_out)

        # 3) Triangulate 3D points and visualize
        pcd_h = find_triangulation(K1, K2, F, pts1, pts2)
        if pcd_h is not None:
            pts3d = dehomogenize(pcd_h)  # Nx3 in cam1 coordinates
            pcd_out = os.path.join(output, f"{name}_pcd.png")
            visualize_pcd(pts3d.T, filename=pcd_out)
