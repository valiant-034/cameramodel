# Hafiz Abdullah Muhammad
# BSAI23034
# CV Assignment 5
import numpy as np
import utils
import os


def find_projection(pts2d, pts3d):
    """
    Computes camera projection matrix M that goes from world 3D coordinates
    to 2D image coordinates.

    [u v 1]^T === M [x y z 1]^T

    Where (u,v) are the 2D image coordinates and (x,y,z) are the world 3D
    coordinates

    Inputs:
    - pts2d: Numpy array of shape (N,2) giving 2D image coordinates
    - pts3d: Numpy array of shape (N,3) giving 3D world coordinates

    Returns:
    - P: Numpy array of shape (3,4) giving the camera projection matrix P

    """
    M = None
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    # Use the DLT algorithm to estimate the 3x4 projection matrix
    # Stack equations of the form:
    # (p1^T X) - u (p3^T X) = 0
    # (p2^T X) - v (p3^T X) = 0
    pts2d = np.asarray(pts2d, dtype=float)
    pts3d = np.asarray(pts3d, dtype=float)

    assert pts2d.shape[0] == pts3d.shape[0] and pts2d.shape[1] == 2 and pts3d.shape[1] == 3

    N = pts2d.shape[0]
    Xh = utils.homogenize(pts3d)  # Nx4

    A = []
    for i in range(N):
        X = Xh[i]
        u, v = pts2d[i]
        # Row for u equation
        A.append(np.hstack([X, np.zeros(4), -u * X]))
        # Row for v equation
        A.append(np.hstack([np.zeros(4), X, -v * X]))
    A = np.asarray(A, dtype=float)

    # Solve Ap = 0 via SVD; solution is the right singular vector with smallest singular value
    _, _, Vt = np.linalg.svd(A)
    p = Vt[-1]
    M = p.reshape(3, 4)

    # Normalize for consistency (optional): make last element 1 if possible
    if np.abs(M[-1, -1]) > 1e-12:
        M = M / M[-1, -1]
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return M


if __name__ == '__main__':
    # Support both dataset layouts: "task1" and "data/task1"
    root = "task1" if os.path.exists("task1") else os.path.join("data", "task1")
    pts2d = np.loadtxt(os.path.join(root, "pts2d.txt"))
    pts3d = np.loadtxt(os.path.join(root, "pts3d.txt"))

    # Alternately, for some of the data, we provide pts1/pts1_3D, which you
    # can check your system on via
    """
    data = np.load(os.path.join("data", "task23", "ztrans", "data.npz"))
    pts2d = data['pts1']
    pts3d = data['pts1_3D']
    """

