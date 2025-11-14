import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from tqdm import tqdm

from .detector import AprilGridDetector
from .geometry import refine_corners_subpixel, create_object_points


class IntrinsicCalibrator:    
    def __init__(self, family: str = "t36h11", tag_real_size: float = 87.8):
        """
        Args:
            family: AprilGrid family (default: "t36h11")
            tag_real_size: Real size of AprilGrid tag in mm
        """
        self.detector = AprilGridDetector(family)
        self.family = family
        self.tag_real_size = tag_real_size
        self.conversion_factor = None
    
    def set_conversion_factor(self, reference_image: np.ndarray) -> None:
        """Calculate pixel-to-mm conversion factor.
        
        Args:
            reference_image: Reference image with known tag size
        """
        gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY) \
            if len(reference_image.shape) == 3 else reference_image
        
        detections = self.detector.detect(gray)
        if len(detections) == 0:
            raise ValueError("No AprilGrid markers in reference image")
        
        ordered_detections = self.detector.get_ordered_detections(detections)
        tag_pixel_size = np.linalg.norm(
            ordered_detections[0].corners[0] - ordered_detections[0].corners[1]
        ).astype(np.float64)
        
        self.conversion_factor = self.tag_real_size / tag_pixel_size
    
    def process_image(self, image_path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """ 
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (image_points, object_points) or None if detection failed
        """
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detections = self.detector.detect(gray)
        
        if len(detections) == 0:
            return None
        
        ordered_detections = self.detector.get_ordered_detections(detections)
        corners = self.detector.get_all_corners(ordered_detections)
        
        corners_refined = refine_corners_subpixel(gray, corners)
        
        # Create 3D object points
        object_points = create_object_points(corners_refined, self.conversion_factor)
        
        image_points = np.array(corners_refined, dtype=np.float32).reshape(-1, 1, 2)
        
        return image_points, object_points
    
    def calibrate_from_folder(self, 
                             folder_path: str,
                             min_corners: Optional[int] = None) -> dict:
        """        
        Args:
            folder_path: folder with calibration images
            min_corners: Minimum expected corners per image
            
        Returns:
            Dictionary with calibration results
        """
        folder_path = Path(folder_path)
        image_paths = sorted(folder_path.glob("*.png")) + sorted(folder_path.glob("*.jpg"))
        
        if len(image_paths) == 0:
            raise ValueError(f"No images found in {folder_path}")
        
        all_image_points = []
        all_object_points = []
        image_shape = None
        
        for image_path in tqdm(image_paths):
            result = self.process_image(str(image_path))
            if result is None:
                continue
            
            image_points, object_points = result
            
            if min_corners is not None:
                if len(object_points) != min_corners:
                    continue
            
            image = cv2.imread(str(image_path))
            image_shape = image.shape[:2]
            
            all_image_points.append(image_points)
            all_object_points.append(object_points)
        
        if len(all_image_points) == 0:
            raise ValueError("No valid calibration images found")
        
        # Perform calibration
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            all_object_points, all_image_points, image_shape[::-1],
            None, None
        )
        
        return {
            "ret": ret,
            "mtx": mtx,
            "dist": dist,
            "rvecs": rvecs,
            "tvecs": tvecs,
            "num_images": len(all_image_points),
            "image_shape": image_shape,
        }
    
    def optimize_calibration(self, 
                            folder_path: str,
                            min_corners: Optional[int] = None,
                            remove_fraction: float = 0.1) -> dict:
        """Iteratively optimize calibration by removing worst images.
        
        Args:
            folder_path: folder with calibration images
            min_corners: expected corners per image
            remove_fraction: fraction of worst images to remove per iteration
            
        Returns:
            Optimized calibration dictionary
        """
        folder_path = Path(folder_path)
        image_paths = sorted(folder_path.glob("*.png")) + sorted(folder_path.glob("*.jpg"))
        
        # Initial processing
        all_image_points = []
        all_object_points = []
        image_shape = None
        valid_paths = []
        
        for image_path in tqdm(image_paths):
            result = self.process_image(str(image_path))
            if result is None:
                continue
            
            image_points, object_points = result
            
            if min_corners is not None:
                if len(object_points) != min_corners:
                    continue
            
            image = cv2.imread(str(image_path))
            image_shape = image.shape[:2]
            
            all_image_points.append(image_points)
            all_object_points.append(object_points)
            valid_paths.append(image_path)
        
        best_ret = float('inf')
        best_result = None
        
        while len(all_image_points) > 10:
            # Test each image removal
            results = []
            for i in range(len(all_image_points)):
                test_obj = all_object_points[:i] + all_object_points[i+1:]
                test_img = all_image_points[:i] + all_image_points[i+1:]
                
                ret, _, _, _, _ = cv2.calibrateCamera(
                    test_obj, test_img, image_shape[::-1], None, None
                )
                results.append((ret, i))
            
            results.sort()
            worst_indices = [idx for _, idx in results[:int(len(results) * remove_fraction)]]
            worst_indices.sort(reverse=True)
            
            # Remove worst images
            for idx in worst_indices:
                all_image_points.pop(idx)
                all_object_points.pop(idx)
                valid_paths.pop(idx)
            
            # Recalibrate
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                all_object_points, all_image_points, image_shape[::-1],
                None, None
            )
            
            if ret < best_ret:
                best_ret = ret
                best_result = {
                    "ret": ret,
                    "mtx": mtx,
                    "dist": dist,
                    "rvecs": rvecs,
                    "tvecs": tvecs,
                    "num_images": len(all_image_points),
                    "image_shape": image_shape,
                }
                print(f"  Iteration: {len(all_image_points)} images, ret={ret:.6f}")
        
        return best_result


class StereoCalibrator:
    def __init__(self, 
                 intrinsic_left: dict,
                 intrinsic_right: dict,
                 family: str = "t36h11"):
        """        
        Args:
            intrinsic_left: Left camera intrinsic calibration dict
            intrinsic_right: Right camera intrinsic calibration dict
            family: AprilGrid family
        """
        self.intrinsic_left = intrinsic_left
        self.intrinsic_right = intrinsic_right
        self.detector = AprilGridDetector(family)
        self.family = family
    
    def calibrate_from_folders(self,
                              left_folder: str,
                              right_folder: str,
                              object_points: np.ndarray,
                              num_images: int = 10) -> dict:
        """        
        
        Args:
            left_folder: left images
            right_folder: right images
            object_points: 3D object points (N, 3)
            num_images: maximum number of image pairs to use
            
        Returns:
            dict with stereo calibration results
        """
        left_folder = Path(left_folder)
        right_folder = Path(right_folder)
        
        left_paths = sorted(left_folder.glob("*.png")) + sorted(left_folder.glob("*.jpg"))
        right_paths = sorted(right_folder.glob("*.png")) + sorted(right_folder.glob("*.jpg"))
        
        all_obj_points = []
        all_img_points_left = []
        all_img_points_right = []
        image_shape = None
        
        count = 0
        for left_path, right_path in tqdm(zip(left_paths, right_paths)):
            if count >= num_images:
                break
            
            left_image = cv2.imread(str(left_path))
            right_image = cv2.imread(str(right_path))
            
            if left_image is None or right_image is None:
                continue
            
            gray_left = cv2.cvtColor(left_image, cv2.COLOR_BGR2GRAY)
            gray_right = cv2.cvtColor(right_image, cv2.COLOR_BGR2GRAY)
            
            # Detect in left
            detections_left = self.detector.detect(gray_left)
            if len(detections_left) == 0:
                continue
            
            ordered_left = self.detector.get_ordered_detections(detections_left)
            corners_left = self.detector.get_all_corners(ordered_left)
            corners_left = refine_corners_subpixel(gray_left, corners_left)
            img_points_left = np.array(corners_left, dtype=np.float32).reshape(-1, 1, 2)
            
            # Detect in right
            detections_right = self.detector.detect(gray_right)
            if len(detections_right) == 0:
                continue
            
            ordered_right = self.detector.get_ordered_detections(detections_right)
            corners_right = self.detector.get_all_corners(ordered_right)
            corners_right = refine_corners_subpixel(gray_right, corners_right)
            img_points_right = np.array(corners_right, dtype=np.float32).reshape(-1, 1, 2)
            
            # Check if same number of points
            if len(img_points_left) != len(img_points_right):
                continue
            
            image_shape = gray_left.shape[:2]
            
            all_obj_points.append(object_points)
            all_img_points_left.append(img_points_left)
            all_img_points_right.append(img_points_right)
            count += 1
        
        if len(all_obj_points) == 0:
            raise ValueError("No valid stereo image pairs found")
                
        # Stereo calibration with fixed intrinsics
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.0001)
        
        ret, CM1, dist1, CM2, dist2, R, T, E, F = cv2.stereoCalibrate(
            all_obj_points, all_img_points_left, all_img_points_right,
            self.intrinsic_left["mtx"], self.intrinsic_left["dist"],
            self.intrinsic_right["mtx"], self.intrinsic_right["dist"],
            image_shape[::-1],
            criteria=criteria,
            flags=cv2.CALIB_FIX_INTRINSIC
        )
        
        return {
            "ret": ret,
            "R": R,
            "T": T,
            "E": E,
            "F": F,
            "mtx_left": CM1,
            "dist_left": dist1,
            "mtx_right": CM2,
            "dist_right": dist2,
            "num_pairs": len(all_obj_points),
            "image_shape": image_shape,
        }
