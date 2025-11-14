import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, asdict, field
from datetime import datetime
from enum import Enum
import yaml


@dataclass
class IntrinsicCalibration:
    """
    Attributes:
        mtx: Camera intrinsic matrix (3x3)
        dist: Distortion coefficients (1x5)
        ret: Reprojection error
        num_images: Number of calibration images used
        image_shape: Original image shape (height, width)
        rvecs: Rotation vectors for each image (optional)
        tvecs: Translation vectors for each image (optional)
        timestamp: When calibration was saved
        calibration_mode: Mode of calibration (intrinsic)
    """
    mtx: np.ndarray
    dist: np.ndarray
    ret: float
    num_images: int
    image_shape: tuple
    rvecs: list = field(default_factory=list)
    tvecs: list = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    calibration_mode: str = field(default="intrinsic")
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'mtx': self.mtx.tolist(),
            'dist': self.dist.tolist(),
            'ret': float(self.ret),
            'num_images': int(self.num_images),
            'image_shape': list(self.image_shape),
            'rvecs': [rv.tolist() if isinstance(rv, np.ndarray) else rv for rv in self.rvecs],
            'tvecs': [tv.tolist() if isinstance(tv, np.ndarray) else tv for tv in self.tvecs],
            'timestamp': self.timestamp,
            'calibration_mode': self.calibration_mode,
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'IntrinsicCalibration':
        return IntrinsicCalibration(
            mtx=np.array(data['mtx'], dtype=np.float32),
            dist=np.array(data['dist'], dtype=np.float32),
            ret=float(data['ret']),
            num_images=int(data['num_images']),
            image_shape=tuple(data['image_shape']),
            rvecs=[np.array(rv, dtype=np.float32) for rv in data.get('rvecs', [])],
            tvecs=[np.array(tv, dtype=np.float32) for tv in data.get('tvecs', [])],
            timestamp=data.get('timestamp', datetime.now().isoformat()),
            calibration_mode=data.get('calibration_mode', "intrinsic"),
        )


@dataclass
class StereoCalibration:
    """    
    Attributes:
        mtx_left: Left camera intrinsic matrix (3x3)
        dist_left: Left camera distortion coefficients (1x5)
        mtx_right: Right camera intrinsic matrix (3x3)
        dist_right: Right camera distortion coefficients (1x5)
        R: Rotation matrix between cameras (3x3)
        T: Translation vector between cameras (3x1)
        ret: Reprojection error
        num_pairs: Number of stereo image pairs used
        image_shape: Original image shape (height, width)
        E: Essential matrix (optional)
        F: Fundamental matrix (optional)
        timestamp: When calibration was saved
        calibration_mode: Mode of calibration (stereo)
    """
    mtx_left: np.ndarray
    dist_left: np.ndarray
    mtx_right: np.ndarray
    dist_right: np.ndarray
    R: np.ndarray
    T: np.ndarray
    ret: float
    num_pairs: int
    image_shape: tuple
    E: Optional[np.ndarray] = None
    F: Optional[np.ndarray] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    calibration_mode: str = field(default="stereo")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for YAML serialization."""
        return {
            'mtx_left': self.mtx_left.tolist(),
            'dist_left': self.dist_left.tolist(),
            'mtx_right': self.mtx_right.tolist(),
            'dist_right': self.dist_right.tolist(),
            'R': self.R.tolist(),
            'T': self.T.tolist(),
            'ret': float(self.ret),
            'num_pairs': int(self.num_pairs),
            'image_shape': list(self.image_shape),
            'E': self.E.tolist() if self.E is not None else None,
            'F': self.F.tolist() if self.F is not None else None,
            'timestamp': self.timestamp,
            'calibration_mode': self.calibration_mode,
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'StereoCalibration':
        """Create from dictionary (after YAML load)."""
        return StereoCalibration(
            mtx_left=np.array(data['mtx_left'], dtype=np.float32),
            dist_left=np.array(data['dist_left'], dtype=np.float32),
            mtx_right=np.array(data['mtx_right'], dtype=np.float32),
            dist_right=np.array(data['dist_right'], dtype=np.float32),
            R=np.array(data['R'], dtype=np.float32),
            T=np.array(data['T'], dtype=np.float32),
            ret=float(data['ret']),
            num_pairs=int(data['num_pairs']),
            image_shape=tuple(data['image_shape']),
            E=np.array(data['E'], dtype=np.float32) if data.get('E') is not None else None,
            F=np.array(data['F'], dtype=np.float32) if data.get('F') is not None else None,
            timestamp=data.get('timestamp', datetime.now().isoformat()),
            calibration_mode=data.get('calibration_mode', "stereo"),
        )

def save_calibration(calib_data: Union[IntrinsicCalibration, StereoCalibration, Dict],
                     output_path: str) -> None:
    """Save calibration data to YAML file with optional summary.
    
    Args:
        calib_data: Calibration data
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    calib_data = calib_data if isinstance(calib_data, dict) else calib_data.to_dict()
  
    output_path = output_path.with_suffix('.yaml')
    with open(output_path, 'w') as f:
        yaml.dump(calib_data, f, default_flow_style=False, sort_keys=False)
    
    

def load_calibration(file_path: str) -> Union[IntrinsicCalibration, StereoCalibration]:
    """Load calibration data from YAML file.
    
    Args:
        file_path: Path to calibration YAML file
    Returns:
        Calibration data object (IntrinsicCalibration or StereoCalibration)
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {file_path}")
    
    with open(file_path, 'r') as f:
        calib_dict = yaml.safe_load(f)
    
    mode = calib_dict.get('calibration_mode', 'intrinsic')
    if mode == 'intrinsic':
        return IntrinsicCalibration.from_dict(calib_dict)
    elif mode == 'stereo':
        return StereoCalibration.from_dict(calib_dict)
    else:
        raise ValueError(f"Unknown calibration mode: {mode}")