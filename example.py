import cv2
import numpy as np

from anchord import AnchorD

# Sensor Depth
sensor_depth = cv2.imread("/path/to/depth_raw.png", cv2.IMREAD_UNCHANGED)
sensor_depth = sensor_depth.astype(np.float64) / 1000.0  # Convert to meters
sensor_depth[sensor_depth == 0] = np.nan
height, width = sensor_depth.shape

# MDE Depth
mde_depth = cv2.imread("/path/to/depth_mde.png", cv2.IMREAD_UNCHANGED)
mde_depth = mde_depth.astype(np.float64)

# RGB
bgr = cv2.imread("/path/to/rgb.png")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# Initialize AnchorD with image dimensions
anchord = AnchorD(width=width, height=height)

# ###################################
# Predict from RGB and sensor depth #
# ###################################
pred = anchord.predict_from_rgb(rgb=rgb, sensor_depth=sensor_depth)
pred_np = np.array(pred)
print(pred_np.shape)

# ##############################################
# # Predict directly from mde and sensor depth #
# ##############################################
pred = anchord.predict(mde_depth=mde_depth, sensor_depth=sensor_depth)
pred_np = np.array(pred)
print(pred_np.shape)
