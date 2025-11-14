import cv2
import numpy as np
from typing import Tuple
from .detector import AprilGridDetector


def refine_corners_subpixel(gray_image: np.ndarray, 
                           corners: np.ndarray,
                           window_size: int = 11,
                           max_iterations: int = 100,
                           epsilon: float = 0.0001) -> np.ndarray:
    """Refine corner positions to sub-pixel accuracy using cv2.cornerSubPix.
    
    Args:
        gray_image: Grayscale image
        corners: Corner coordinates (N, 2) as float32
        window_size: Search window size (must be odd)
        max_iterations: Maximum iterations
        epsilon: Convergence epsilon
        
    Returns:
        Refined corner coordinates (N, 2) as float64
    """
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 
                max_iterations, epsilon)
    
    corners = np.array(corners, dtype=np.float32)
    corners_refined = cv2.cornerSubPix(gray_image, corners, 
                                       (window_size, window_size), 
                                       (-1, -1), criteria)
    
    return np.array(corners_refined, dtype=np.float64)


def create_object_points(corners_2d: np.ndarray, 
                        scale_factor: float = 1.0) -> np.ndarray:
    """Create 3D object points from 2D corners (Z=0).
    
    Args:
        corners_2d: 2D corner coordinates (N, 2)
        scale_factor: Scale factor for coordinates (e.g., pixels to mm)
        
    Returns:
        3D object points (N, 3) with Z=0
    """
    corners_2d_scaled = corners_2d * scale_factor
    object_points = np.zeros((corners_2d_scaled.shape[0], 3), dtype=np.float32)
    object_points[:, :2] = corners_2d_scaled
    return object_points


def get_world_space_origin(camera_matrix: np.ndarray,
                          dist_coeffs: np.ndarray,
                          object_points: np.ndarray,
                          origin_image: np.ndarray,
                          april_grid_family: str = "t36h11") -> Tuple[np.ndarray, np.ndarray]:
    """ 
    Args:
        camera_matrix: Camera intrinsic matrix (3x3)
        dist_coeffs: Distortion coefficients
        object_points: 3D object points (N, 3)
        origin_image: Image showing world origin marker
        april_grid_family: AprilGrid family
        
    Returns:
        Tuple of (R, T) - rotation matrix (3x3) and translation vector (3x1)
    """
    gray = cv2.cvtColor(origin_image, cv2.COLOR_BGR2GRAY) \
        if len(origin_image.shape) == 3 else origin_image
    
    detector = AprilGridDetector(april_grid_family)
    detections = detector.detect(gray)
    
    if len(detections) == 0:
        raise ValueError("No AprilGrid markers detected in origin image")
    
    ordered_detections = detector.get_ordered_detections(detections)
    image_points = detector.get_all_corners(ordered_detections)
    image_points = refine_corners_subpixel(gray, image_points)
    image_points = np.array(image_points, dtype=np.float32).reshape(-1, 1, 2)
    
    success, rvec, tvec = cv2.solvePnP(object_points, image_points, 
                                       camera_matrix, dist_coeffs)
    
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec


def get_cam_to_world_transforms(R_cam1_world: np.ndarray,
                               T_cam1_world: np.ndarray,
                               R_cam2_cam1: np.ndarray,
                               T_cam2_cam1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Transform camera2 to world using camera1 to world and relative transform.
    
    Args:
        R_cam1_world: Rotation from world to cam1 (3x3)
        T_cam1_world: Translation from world to cam1 (3x1)
        R_cam2_cam1: Rotation from cam1 to cam2 (3x3)
        T_cam2_cam1: Translation from cam1 to cam2 (3x1)
        
    Returns:
        Tuple of (R_cam2_world, T_cam2_world)
    """
    R_cam2_world = R_cam2_cam1 @ R_cam1_world
    T_cam2_world = R_cam2_cam1 @ T_cam1_world + T_cam2_cam1
    
    return R_cam2_world, T_cam2_world


def undistort_image(image: np.ndarray,
                   camera_matrix: np.ndarray,
                   dist_coeffs: np.ndarray,
                   new_camera_matrix: np.ndarray = None) -> np.ndarray:
    """Undistort an image using calibration parameters.
    
    Args:
        image: Input image (BGR or grayscale)
        camera_matrix: Camera intrinsic matrix (3x3)
        dist_coeffs: Distortion coefficients
        new_camera_matrix: Optional new camera matrix (uses default if None)
        
    Returns:
        Undistorted image
    """
    if new_camera_matrix is None:
        new_camera_matrix = camera_matrix
    
    undistorted = cv2.undistort(image, camera_matrix, dist_coeffs, 
                               newCameraMatrix=new_camera_matrix)
    return undistorted


def rectify_stereo_pair(left_image: np.ndarray,
                       right_image: np.ndarray,
                       camera_matrix_left: np.ndarray,
                       camera_matrix_right: np.ndarray,
                       dist_left: np.ndarray,
                       dist_right: np.ndarray,
                       R: np.ndarray,
                       T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rectify stereo image pair.
    
    Args:
        left_image: Left image
        right_image: Right image
        camera_matrix_left: Left camera intrinsic (3x3)
        camera_matrix_right: Right camera intrinsic (3x3)
        dist_left: Left distortion coefficients
        dist_right: Right distortion coefficients
        R: Relative rotation between cameras (3x3)
        T: Relative translation between cameras (3x1)
        
    Returns:
        Tuple of (rectified_left, rectified_right)
    """
    height, width = left_image.shape[:2]
    
    R1, R2, P1, P2, Q, validRoiL, validRoiR = cv2.stereoRectify(
        camera_matrix_left, dist_left,
        camera_matrix_right, dist_right,
        (width, height), R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    
    map1_left, map2_left = cv2.initUndistortRectifyMap(
        camera_matrix_left, dist_left, R1, P1, (width, height), cv2.CV_32F
    )
    map1_right, map2_right = cv2.initUndistortRectifyMap(
        camera_matrix_right, dist_right, R2, P2, (width, height), cv2.CV_32F
    )
    
    rectified_left = cv2.remap(left_image, map1_left, map2_left, cv2.INTER_LINEAR)
    rectified_right = cv2.remap(right_image, map1_right, map2_right, cv2.INTER_LINEAR)
    
    return rectified_left, rectified_right
