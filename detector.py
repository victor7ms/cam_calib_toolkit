import cv2
import numpy as np
from aprilgrid import Detector
from typing import List, Tuple, Optional


class AprilGridDetector:
    def __init__(self, family: str = "t36h11"):
        """        
        Args:
            family: AprilGrid family string (default: "t36h11")
        """
        self.family = family
        self.detector = Detector(family)
    
    def detect(self, gray_image: np.ndarray) -> List:
        """Detect AprilGrid markers in an image.
        
        Args:
            gray_image: Grayscale image (H x W)
            
        Returns:
            List of detection objects with tag_id and corners
        """
        return self.detector.detect(gray_image)
    
    def get_ordered_detections(self, detections: List) -> List:
        """Sort detections by tag ID.
        
        Args:
            detections: List of detection objects
            
        Returns:
            Sorted list of detections by tag_id
        """
        if len(detections) == 0:
            return []
        
        detection_orders = np.argsort([d.tag_id for d in detections])
        ordered_detections = [detections[i] for i in detection_orders]
        return ordered_detections
    
    def get_all_corners(self, detections: List) -> np.ndarray:
        """Extract all corners from detections.
        
        Args:
            detections: List of (ordered) detection objects
            
        Returns:
            Array of shape (N, 2) with corner coordinates [x, y]
        """
        all_corners = []
        for detection in detections:
            corners = np.array(detection.corners, dtype=np.float64)
            all_corners.append(corners)
        
        all_corners_array = np.array(all_corners, dtype=np.float64)
        # Reshape to (N, 2) where N = num_detections * 4
        all_corners_array = all_corners_array.reshape(-1, 2)
        
        return all_corners_array
    
    def detect_and_extract(self, gray_image: np.ndarray) -> Tuple[List, np.ndarray]:
        """Detect markers and extract corners in one call.
        
        Args:
            gray_image: Grayscale image
            
        Returns:
            Tuple of (ordered_detections, corners_array)
        """
        detections = self.detect(gray_image)
        if len(detections) == 0:
            return [], np.array([], dtype=np.float64)
        
        ordered_detections = self.get_ordered_detections(detections)
        corners = self.get_all_corners(ordered_detections)
        
        return ordered_detections, corners