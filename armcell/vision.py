"""Overhead RGB-D camera + OpenCV colour detection -> 3-D pick points.

Pipeline
--------
1. Render RGB + depth from a fixed camera above the pick area.
2. Convert the depth buffer to metric depth and back-project every pixel to a
   3-D world point using the inverse of (projection · view).
3. Keep only pixels 2-12 cm above the floor: rejects the coloured drop-zone
   mats and the (blue-ish) robot links -- colour alone would not.
4. HSV threshold per colour, morphological clean-up, contour -> blob.
5. The pick point is the median of the blob's top-face points, so it is
   robust to edge pixels and partial occlusion.

No ground-truth simulator state is used for detection; the segmentation mask
from PyBullet is only used in tests to measure the detection error.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pybullet as p

# HSV ranges (OpenCV: H 0-179). Red wraps around 0, hence two ranges.
HSV_RANGES = {
    "red": [((0, 120, 70), (8, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "green": [((45, 120, 60), (85, 255, 255))],
    "blue": [((100, 120, 60), (130, 255, 255))],
}
MIN_HEIGHT = 0.02      # m above floor  (rejects floor + drop-zone mats)
MAX_HEIGHT = 0.12      # m above floor  (rejects the robot itself if it is in view)
MIN_AREA_PX = 60
MAX_AREA_PX = 5000


@dataclass
class Detection:
    color: str
    xyz_top: np.ndarray        # centre of the top face, world frame (m)
    pixel: tuple[int, int]     # (u, v) centroid in the image
    area_px: int


class OverheadCamera:
    def __init__(self, cid: int, eye=(0.55, 0.12, 1.0), target=(0.55, 0.12, 0.0),
                 width: int = 640, height: int = 480, fov: float = 40.0,
                 near: float = 0.1, far: float = 2.0):
        self.cid, self.w, self.h = cid, width, height
        self.near, self.far = near, far
        self.view = p.computeViewMatrix(eye, target, [1, 0, 0], physicsClientId=cid)
        self.proj = p.computeProjectionMatrixFOV(fov, width / height, near, far,
                                                 physicsClientId=cid)
        # PyBullet matrices are column-major flat lists
        V = np.array(self.view).reshape(4, 4).T
        P = np.array(self.proj).reshape(4, 4).T
        self._inv_pv = np.linalg.inv(P @ V)

    def capture(self):
        """Return (rgb uint8 HxWx3, depth_buffer float HxW, seg int HxW)."""
        _, _, rgba, depth, seg = p.getCameraImage(
            self.w, self.h, self.view, self.proj, renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.cid)
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(self.h, self.w, 4)[:, :, :3]
        depth = np.asarray(depth, dtype=np.float32).reshape(self.h, self.w)
        seg = np.asarray(seg).reshape(self.h, self.w)
        return rgb, depth, seg

    def backproject(self, depth_buffer: np.ndarray) -> np.ndarray:
        """Depth buffer (0..1) -> HxWx3 array of world points."""
        v, u = np.mgrid[0:self.h, 0:self.w]
        x_ndc = (2.0 * (u + 0.5) / self.w) - 1.0
        y_ndc = 1.0 - (2.0 * (v + 0.5) / self.h)
        z_ndc = 2.0 * depth_buffer - 1.0
        ndc = np.stack([x_ndc, y_ndc, z_ndc, np.ones_like(z_ndc)], axis=-1).reshape(-1, 4)
        world = ndc @ self._inv_pv.T
        world = world[:, :3] / world[:, 3:4]
        return world.reshape(self.h, self.w, 3)


def detect_blocks(cam: OverheadCamera, colors=("red", "green", "blue"),
                  return_debug: bool = False):
    rgb, depth, _ = cam.capture()
    pts = cam.backproject(depth)
    raised = ((pts[:, :, 2] > MIN_HEIGHT) & (pts[:, :, 2] < MAX_HEIGHT)).astype(np.uint8)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    kernel = np.ones((3, 3), np.uint8)
    detections: list[Detection] = []
    debug = rgb.copy()

    for color in colors:
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in HSV_RANGES[color]:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask &= raised * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = int(cv2.contourArea(cnt))
            if not MIN_AREA_PX <= area <= MAX_AREA_PX:
                continue
            blob = np.zeros_like(mask)
            cv2.drawContours(blob, [cnt], -1, 255, thickness=-1)
            blob_pts = pts[(blob > 0) & (mask > 0)]
            z_top = np.percentile(blob_pts[:, 2], 90)
            top = blob_pts[np.abs(blob_pts[:, 2] - z_top) < 0.006]
            xyz = np.median(top, axis=0)
            m = cv2.moments(cnt)
            uv = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
            detections.append(Detection(color, xyz, uv, area))
            if return_debug:
                cv2.drawContours(debug, [cnt], -1, (255, 255, 0), 2)
                cv2.drawMarker(debug, uv, (20, 20, 20), cv2.MARKER_CROSS, 14, 2)
                label = f"{color} ({xyz[0]:.3f}, {xyz[1]:.3f}) m"
                for col, th in (((255, 255, 255), 4), ((20, 20, 20), 1)):
                    cv2.putText(debug, label, (uv[0] + 14, uv[1] + 5), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, col, th, cv2.LINE_AA)
    if return_debug:
        return detections, debug
    return detections
