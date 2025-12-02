[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/UWEq5dk1)
# Computer Vision Assignment 05
## Camera Geometry, Epipolar Geometry & 3D Reconstruction

**Student:** Hafiz Abdullah Muhammad  
**Roll Number:** BSAI23034  
**Course:** Computer Vision  
**Semester:** Fall 2024

---

## 📋 Overview

This assignment implements fundamental computer vision algorithms for camera geometry and stereo vision:

| Task | Description | Algorithm |
|------|-------------|-----------|
| **Task 1** | Camera Projection Matrix Estimation | Direct Linear Transform (DLT) |
| **Task 2** | Fundamental Matrix & Epipolar Geometry | Normalized 8-Point Algorithm |
| **Task 3** | 3D Triangulation | Essential Matrix Decomposition + Cheirality Check |

---

## 📁 Project Structure

```
├── main.py              # Main orchestrator - runs all tasks
├── task1.py             # DLT projection matrix estimation
├── task23.py            # Fundamental matrix, epipoles, triangulation
├── utils.py             # Helper functions (homogenize, visualize, etc.)
├── data/
│   ├── task1/
│   │   ├── pts2d.txt    # 2D image points
│   │   └── pts3d.txt    # 3D world points
│   └── task23/
│       ├── temple/      # Temple dataset
│       ├── inwards/     # Inwards camera motion
│       ├── reallyInwards/
│       ├── xtrans/      # X-axis translation
│       ├── ytrans/      # Y-axis translation
│       ├── ztrans/      # Z-axis translation
│       ├── xyztrans/    # Combined XYZ translation
│       ├── zrtrans/     # Z translation + rotation
│       └── zrtransrot/  # Complex motion
└── results/
    ├── task1/           # Projection matrix results
    ├── task2/           # Fundamental matrices & epipolar images
    └── task3/           # Triangulation results & point clouds
```

---

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.\.venv\Scripts\activate

# Install dependencies
pip install numpy opencv-python matplotlib
```

### 2. Run All Tasks

```bash
python main.py
```

This will:
- Process all datasets
- Save results to `results/` folder
- Generate metrics and visualizations
- Print summary to console

### Command Line Options

```bash
# Show help
python main.py --help

# Basic usage with input/output folders
python main.py --input_folder data --output_folder results

# Run specific task(s)
python main.py --task 1           # Only Task 1 (Projection)
python main.py --task 2 3         # Only Tasks 2 & 3
python main.py -t 1 2 3           # All tasks (default)

# Run on specific dataset(s)
python main.py --dataset temple   # Only temple dataset
python main.py -d temple inwards  # Multiple datasets

# Save extra files (txt summaries, matrices, CSV)
python main.py --save-extras

# Other options
python main.py --no-log           # Don't save log to summary.txt
python main.py --verbose          # Verbose output
```

| Option | Short | Description |
|--------|-------|-------------|
| `--input_folder` | | Path to input data folder (default: data) |
| `--output_folder` | | Path to output results folder (default: results) |
| `--task` | `-t` | Task(s) to run: 1, 2, 3 (default: all) |
| `--dataset` | `-d` | Specific dataset(s) to process |
| `--save-extras` | | Save additional txt/csv files (matrices, summaries) |
| `--no-log` | | Disable logging to summary.txt |
| `--verbose` | `-v` | Enable verbose output |

---

## 📊 Tasks Description

### Task 1: Camera Projection Matrix (DLT)

Estimates the 3×4 projection matrix **M** from 2D-3D point correspondences.

**Algorithm:**
1. Normalize 2D and 3D points (Hartley normalization)
2. Build constraint matrix **A** (2n × 12)
3. Solve using SVD: `A = UΣVᵀ`
4. Reshape solution to 3×4 matrix
5. Denormalize: `M = T₂ᵈ⁻¹ · M' · T₃ᵈ`

**Metrics:** Reprojection RMSE, Mean Error, Max Error

---

### Task 2: Fundamental Matrix & Epipolar Geometry

Estimates the fundamental matrix **F** using the normalized 8-point algorithm.

**Algorithm:**
1. Normalize point correspondences
2. Build constraint matrix from `xᵀFx' = 0`
3. Solve via SVD, enforce rank-2 constraint
4. Denormalize: `F = T₂ᵀ · F' · T₁`

**Epipoles:** Computed as null spaces of F and Fᵀ

**Metrics:** Sampson Error (mean, median), comparison with OpenCV

---

### Task 3: Triangulation & 3D Reconstruction

Recovers 3D structure from stereo correspondences.

**Algorithm:**
1. Compute Essential Matrix: `E = K₂ᵀ · F · K₁`
2. Decompose E via SVD → 4 possible (R, t) pairs
3. Triangulate points for each pose
4. Select pose with most positive-depth points (cheirality check)

**Output:** 3D point clouds, rotation matrix R, translation vector t

---

## 📈 Results

### Datasets Processed

| Dataset | Points | Description |
|---------|--------|-------------|
| temple | 110 | Standard stereo pair |
| inwards | 110 | Inward camera motion |
| reallyInwards | 110 | Stronger inward motion |
| xtrans | 110 | Pure X translation |
| ytrans | 110 | Pure Y translation |
| ztrans | 110 | Pure Z translation |
| xyztrans | 110 | Combined translation |
| zrtrans | 110 | Z translation + rotation |
| zrtransrot | 110 | Complex motion |

### Sample Output

```
===== Task 1: Projection Matrix (DLT) =====
Reprojection Error:
  RMSE: 0.001832 pixels
  Mean: 0.001724 pixels
  Max:  0.002849 pixels

===== Task 2: Fundamental Matrix =====
Dataset: temple
  Sampson Error: mean=0.1028, median=0.0531
  ||F - s·F_cv||: 3.19e-14

===== Task 3: Triangulation =====
Dataset: temple
  Points: 110, Positive Depth: 110 (100%)
  Depth: mean=3.76, range=[3.55, 4.06]
```

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | ≥1.20 | Matrix operations, SVD |
| opencv-python | ≥4.5 | Image I/O, cv2.triangulatePoints |
| matplotlib | ≥3.5 | Visualization |

---

## 📝 Files Description

| File | Description |
|------|-------------|
| `task1.py` | `find_projection(pts2d, pts3d)` - DLT implementation |
| `task23.py` | `find_fundamental_matrix(pts1, pts2)` - Normalized 8-point |
| | `compute_epipoles(F)` - Epipole computation |
| | `find_triangulation(K1, K2, F, pts1, pts2)` - 3D reconstruction |
| `utils.py` | Helper functions (DO NOT MODIFY) |
| `main.py` | Orchestrator - runs all tasks, saves results |

---

## 🎯 Key Equations

**Projection:** `x = MX` where M is 3×4, X is homogeneous 3D point

**Epipolar Constraint:** `xᵀFx' = 0`

**Essential Matrix:** `E = K₂ᵀFK₁`

**Triangulation:** `x = P₁X`, `x' = P₂X` → solve via SVD

---
