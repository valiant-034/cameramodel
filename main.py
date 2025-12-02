# BSAI23034
# Hafiz Abdullah Muhammad
# Assignment 05

import os
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")

import sys
import argparse
import numpy as np
import cv2

from utils import homogenize, dehomogenize, draw_epipolar, visualize_pcd
from task1 import find_projection
from task23 import find_fundamental_matrix, compute_epipoles


def ensure_dirs(output_folder="results"):
    """Create output directory structure."""
    out_root = output_folder
    subdirs = [
        os.path.join(out_root, "task1"),
        os.path.join(out_root, "task2"),
        os.path.join(out_root, "task3"),
    ]
    if not os.path.exists(out_root):
        os.makedirs(out_root)
    for d in subdirs:
        if not os.path.exists(d):
            os.makedirs(d)
    return out_root, subdirs


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            try:
                s.flush()
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def sampson_error(F, pts1, pts2):
    x1 = homogenize(pts1)  # Nx3
    x2 = homogenize(pts2)  # Nx3
    Fx1 = (F @ x1.T).T  # Nx3
    Ftx2 = (F.T @ x2.T).T  # Nx3
    numer = (np.sum(x2 * (F @ x1.T).T, axis=1)) ** 2
    denom = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    denom = np.where(denom == 0, 1e-12, denom)
    return numer / denom


def decompose_essential(E):
    U, S, Vt = np.linalg.svd(E)
    # enforce rank-2
    s = (S[0] + S[1]) / 2.0
    E = U @ np.diag([s, s, 0.0]) @ Vt

    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U @ Vt) < 0:
        Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    R_candidates = [U @ W @ Vt, U @ W.T @ Vt]
    R_candidates = [R if np.linalg.det(R) > 0 else -R for R in R_candidates]
    t_candidates = [U[:, 2], -U[:, 2]]
    return R_candidates, t_candidates


def select_pose_and_triangulate(K1, K2, F, pts1, pts2):
    E = K2.T @ F @ K1
    R_list, t_list = decompose_essential(E)
    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])

    best = {"count": -1, "P2": None, "R": None, "t": None, "Xh": None}

    for R in R_list:
        for t in t_list:
            P2 = K2 @ np.hstack([R, t.reshape(3, 1)])
            Xh = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T).T  # Nx4
            X = dehomogenize(Xh)
            Z1 = X[:, 2]
            X2 = (R @ X.T + t.reshape(3, 1)).T
            Z2 = X2[:, 2]
            count = int(np.sum((Z1 > 0) & (Z2 > 0)))
            if count > best["count"]:
                best = {"count": count, "P2": P2, "R": R, "t": t, "Xh": Xh}
    return best


def reprojection_rmse(P, Xh, pts):
    Xh = np.asarray(Xh)
    pred = (P @ Xh.T).T
    pred = pred[:, :2] / pred[:, 2:3]
    err = np.linalg.norm(pred - pts, axis=1)
    return float(np.sqrt(np.mean(err ** 2))), pred


def run_task1(out_task1, input_folder="data"):
    """Run Task 1: Camera Projection Matrix (DLT)."""
    # Data path handling
    root = os.path.join(input_folder, "task1")
    if not os.path.exists(root):
        root = "task1" if os.path.exists("task1") else os.path.join("data", "task1")
    pts2d = np.loadtxt(os.path.join(root, "pts2d.txt"))
    pts3d = np.loadtxt(os.path.join(root, "pts3d.txt"))

    M = find_projection(pts2d, pts3d)

    # Metrics: reprojection RMSE
    Xh = homogenize(pts3d)
    rmse, pred = reprojection_rmse(M, Xh, pts2d)

    # Save
    np.savetxt(os.path.join(out_task1, "projection_matrix.txt"), M)
    np.savetxt(os.path.join(out_task1, "reprojected_points.txt"), pred)
    np.savetxt(os.path.join(out_task1, "reprojection_error_per_point.txt"),
               np.linalg.norm(pred - pts2d, axis=1))

    # Print
    print("=== Task 1 ===")
    print("Projection matrix M:\n", M)
    print(f"Reprojection RMSE: {rmse:.6f} pixels")


def run_task23(out_task2, out_task3, input_folder="data", datasets=None, save_extras=False):
    """Run Task 2 & 3: Fundamental Matrix, Epipolar Geometry, and Triangulation.
    
    Args:
        save_extras: If True, save additional txt summaries and CSV files.
    """
    data_root = os.path.join(input_folder, "task23")
    if not os.path.exists(data_root):
        data_root = "task23" if os.path.exists("task23") else os.path.join("data", "task23")
    names = [n for n in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, n))]
    names.sort()
    
    # Filter datasets if specified
    if datasets:
        names = [n for n in names if n in datasets]

    summary_rows = []  # for CSV at the end (only if save_extras)
    for name in names:
        print(f"\n=== Dataset: {name} ===")
        img1 = cv2.imread(os.path.join(data_root, name, "im1.png"))
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2 = cv2.imread(os.path.join(data_root, name, "im2.png"))
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        data = np.load(os.path.join(data_root, name, "data.npz"))
        pts1 = data['pts1'].astype(float)
        pts2 = data['pts2'].astype(float)
        K1 = data['K1']
        K2 = data['K2']

        # Task 2: Fundamental matrix and epipolar geometry
        F = find_fundamental_matrix(img1.shape, pts1, pts2)
        rankF = np.linalg.matrix_rank(F)
        e1, e2 = compute_epipoles(F)

        errs = sampson_error(F, pts1, pts2)
        # Additional stats
        errs_mean = float(np.mean(errs))
        errs_median = float(np.median(errs))
        errs_std = float(np.std(errs))
        errs_p90 = float(np.percentile(errs, 90))
        prop_gt1px = float(np.mean(errs > 1.0))

        # Comparison vs OpenCV 8-point
        F_cv = None
        try:
            F_cv, _ = cv2.findFundamentalMat(pts1, pts2, cv2.FM_8POINT)
        except Exception:
            F_cv = None
        F_cv_diff = None
        if F_cv is not None and F_cv.size == 9:
            F_cv = F_cv.reshape(3, 3).astype(float)
            # Scale-match F_cv to F to compare via Frobenius norm
            denom = np.sum(F_cv * F_cv)
            s = (np.sum(F_cv * F) / denom) if denom != 0 else 1.0
            F_cv_scaled = s * F_cv
            F_cv_diff = float(np.linalg.norm(F - F_cv_scaled, ord='fro'))
        
        print("Fundamental Matrix F:\n", F)
        print(f"rank(F) = {rankF}")
        print("e1 (homog):", e1)
        print("e2 (homog):", e2)
        print(f"Sampson error: mean={errs_mean:.6e}, median={errs_median:.6e}")
        print(f"Sampson stats: std={errs_std:.6e}, p90={errs_p90:.6e}, prop(>1px)={prop_gt1px:.3f}")
        if F_cv_diff is not None:
            print(f"OpenCV 8-point comparison: ||F - s*Fcv||_F = {F_cv_diff:.6e}")

        epi_path = os.path.join(out_task2, f"{name}_epipolar.png")
        draw_epipolar(img1, img2, F, pts1, pts2, epi1=e1, epi2=e2, filename=epi_path)

        # Task 3: Triangulation and simple metrics
        best = select_pose_and_triangulate(K1, K2, F, pts1, pts2)
        Xh = best["Xh"]
        X = dehomogenize(Xh)
        posZ = int(np.sum(X[:, 2] > 0))
        fracPosZ = posZ / X.shape[0]
        depth_mean = float(np.mean(X[:, 2]))
        depth_median = float(np.median(X[:, 2]))
        depth_min = float(np.min(X[:, 2]))
        depth_max = float(np.max(X[:, 2]))

        # Reprojection RMSE for both views
        P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
        rmse1, _ = reprojection_rmse(P1, Xh, pts1)
        rmse2, _ = reprojection_rmse(best["P2"], Xh, pts2)
        print(f"Triangulated points: {X.shape[0]}")
        print(f"Positive depth (cam1 & cam2 best pose): ~{best['count']} (cam1 pos {posZ}, frac {fracPosZ:.2%})")
        print(f"Reprojection RMSE img1: {rmse1:.6f} px, img2: {rmse2:.6f} px")
        print(f"Depth stats Z: mean={depth_mean:.6f}, median={depth_median:.6f}, min={depth_min:.6f}, max={depth_max:.6f}")

        # Save numeric matrices and summaries (only if save_extras is True)
        if save_extras:
            E = K2.T @ F @ K1
            np.savetxt(os.path.join(out_task2, f"{name}_F.txt"), F)
            if F_cv is not None:
                np.savetxt(os.path.join(out_task2, f"{name}_opencv_F.txt"), F_cv)
            np.savetxt(os.path.join(out_task3, f"{name}_E.txt"), E)
            R = best["R"]
            t = best["t"].reshape(3,)
            P2 = best["P2"]
            np.savetxt(os.path.join(out_task3, f"{name}_R.txt"), R)
            np.savetxt(os.path.join(out_task3, f"{name}_t.txt"), t)
            np.savetxt(os.path.join(out_task3, f"{name}_P1.txt"), P1)
            np.savetxt(os.path.join(out_task3, f"{name}_P2.txt"), P2)

            # Per-dataset text summary
            summary_file_path = os.path.join(out_task2, f"{name}_summary.txt")
            with open(summary_file_path, 'w', encoding='utf-8') as sf:
                sf.write(f"Dataset: {name}\n")
                sf.write("F:\n" + np.array2string(F, formatter={'float_kind':lambda x: f"{x: .6e}"}) + "\n")
                if F_cv is not None:
                    sf.write("OpenCV F:\n" + np.array2string(F_cv, formatter={'float_kind':lambda x: f"{x: .6e}"}) + "\n")
                    if F_cv_diff is not None:
                        sf.write(f"||F - s*Fcv||_F: {F_cv_diff:.6e}\n")
                sf.write(f"rank(F)={rankF}\n")
                sf.write(f"Sampson mean={errs_mean:.6e}, median={errs_median:.6e}, std={errs_std:.6e}, p90={errs_p90:.6e}, prop>1px={prop_gt1px:.3f}\n")
                sf.write(f"RMSE img1={rmse1:.6f}, img2={rmse2:.6f}\n")
                sf.write(f"Depth mean={depth_mean:.6f}, median={depth_median:.6f}, min={depth_min:.6f}, max={depth_max:.6f}\n")
                sf.write(f"Triangulated N={X.shape[0]}, positiveDepthBest={best['count']}, cam1Pos={posZ}, frac={fracPosZ:.4f}\n")

            # Accumulate summary row
            summary_rows.append([
                name, errs_mean, errs_median, errs_std, errs_p90, prop_gt1px,
                rmse1, rmse2, int(X.shape[0]), int(best['count']), float(fracPosZ),
            ])

            # Save numeric results
            np.savetxt(os.path.join(out_task3, f"{name}_points_xyz.txt"), X)

        # Save point cloud visualization (always saved)
        pcd_path = os.path.join(out_task3, f"{name}_pcd.png")
        visualize_pcd(X.T, filename=pcd_path)

    # Write overall CSV summary (only if save_extras is True)
    if save_extras and summary_rows:
        import csv
        csv_path = os.path.join(out_task2, "..", "summary_table.csv")
        with open(csv_path, 'w', newline='', encoding='utf-8') as cf:
            writer = csv.writer(cf)
            writer.writerow([
                "dataset", "sampson_mean", "sampson_median", "sampson_std", "sampson_p90", "sampson_prop_gt1px",
                "rmse_img1", "rmse_img2", "N_triangulated", "N_posdepth_best", "frac_posdepth_cam1"
            ])
            for r in summary_rows:
                writer.writerow(r)


def parse_args():
    parser = argparse.ArgumentParser(
        description="CV Assignment 5: Camera Geometry & Stereo Vision",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                              # Run all tasks with defaults
  python main.py --input_folder data --output_folder results  # Specify input/output folders
  python main.py --task 1                                     # Run only Task 1
  python main.py --task 2 3                                   # Run Tasks 2 and 3
  python main.py --dataset temple                             # Run only on temple dataset
  python main.py --no-log                                     # Don't save log to file
"""
    )
    parser.add_argument(
        "--input_folder",
        type=str,
        default="data",
        help="Path to input folder containing task1/ and task23/ data. Default: data"
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default="results",
        help="Path to output folder for saving results. Default: results"
    )
    parser.add_argument(
        "--task", "-t",
        nargs="+",
        type=int,
        choices=[1, 2, 3],
        default=[1, 2, 3],
        help="Task(s) to run (1=Projection, 2=Fundamental, 3=Triangulation). Default: all"
    )
    parser.add_argument(
        "--dataset", "-d",
        nargs="+",
        type=str,
        default=None,
        help="Specific dataset(s) to process (e.g., temple, inwards). Default: all"
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable logging output to summary.txt"
    )
    parser.add_argument(
        "--save-extras",
        action="store_true",
        help="Save additional txt summaries, matrices, and CSV files for task 2 & 3"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # Setup directories
    out_root, (out_t1, out_t2, out_t3) = ensure_dirs(args.output_folder)
    summary_path = os.path.join(out_root, "summary.txt")
    
    if args.verbose:
        print(f"Input folder: {args.input_folder}")
        print(f"Output folder: {args.output_folder}")
        print(f"Tasks to run: {args.task}")
        if args.dataset:
            print(f"Datasets: {args.dataset}")
    
    # Optionally tee stdout to log file
    if args.no_log:
        # Run without logging to file
        if 1 in args.task:
            run_task1(out_t1, args.input_folder)
        if 2 in args.task or 3 in args.task:
            run_task23(out_t2, out_t3, args.input_folder, args.dataset, args.save_extras)
    else:
        # Tee all stdout to both console and summary file
        with open(summary_path, "w", encoding="utf-8") as logf:
            old_stdout = sys.stdout
            sys.stdout = Tee(sys.stdout, logf)
            try:
                if 1 in args.task:
                    run_task1(out_t1, args.input_folder)
                if 2 in args.task or 3 in args.task:
                    run_task23(out_t2, out_t3, args.input_folder, args.dataset, args.save_extras)
                print(f"\nSaved full run log to: {summary_path}")
            finally:
                sys.stdout = old_stdout
