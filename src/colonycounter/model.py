import numpy as np
from ultralytics import YOLO
import cv2

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

class ColonyDetector:
    def __init__(self, model_path, iou_thresh=0.4, confidence = 0.2, contamination = 0.05):
        """
        Initializes the YOLO model and sets the merge threshold.
        """
        self.model = YOLO(model_path)
        self.iou_thresh = iou_thresh
        self.confidence = confidence
        self.contamination = contamination

    def merge_boxes_vectorized(self, boxes, scores):
        """
        Merge overlapping boxes after NMS, keeping the highest confidence score.
        """
        if len(boxes) == 0:
            return boxes, scores

        boxes = boxes.copy()
        scores = scores.copy()
        merged_boxes = []
        merged_scores = []

        while len(boxes) > 0:
            # Take the box with the highest score
            idx = np.argmax(scores)
            base_box = boxes[idx]
            base_score = scores[idx]
            to_merge_idx = [idx]

            # Check IoU with all other boxes
            for i in range(len(boxes)):
                if i != idx:
                    # Intersection coordinates
                    x1 = max(base_box[0], boxes[i][0])
                    y1 = max(base_box[1], boxes[i][1])
                    x2 = min(base_box[2], boxes[i][2])
                    y2 = min(base_box[3], boxes[i][3])
                    
                    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
                    box_area = (base_box[2]-base_box[0])*(base_box[3]-base_box[1]) + \
                               (boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1]) - inter_area
                    
                    iou = inter_area / box_area if box_area > 0 else 0
                    if iou > self.iou_thresh:
                        to_merge_idx.append(i)

            # Average coordinates of all boxes to merge
            merged_x1 = np.mean([boxes[i][0] for i in to_merge_idx])
            merged_y1 = np.mean([boxes[i][1] for i in to_merge_idx])
            merged_x2 = np.mean([boxes[i][2] for i in to_merge_idx])
            merged_y2 = np.mean([boxes[i][3] for i in to_merge_idx])

            merged_boxes.append([merged_x1, merged_y1, merged_x2, merged_y2])
            merged_scores.append(base_score)

            # Remove merged boxes using a mask
            mask = np.ones(len(boxes), dtype=bool)
            mask[to_merge_idx] = False
            boxes = boxes[mask]
            scores = scores[mask]

        return np.array(merged_boxes), np.array(merged_scores)

    def extract_features(self, crop):
        """Extracts a feature vector from a cropped image of a detection."""
        if crop.size == 0:
            return np.zeros(5)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # 1. Geometry: Area & Aspect Ratio
        h, w = gray.shape
        area = h * w

    # 2. RGB Mean & Std Dev (Overall brightness and color balance)
        # Using specific channels can help if colonies have a distinct tint
        mean_rgb, std_rgb = cv2.meanStdDev(crop)
        
        # 3. HSV Features (Great for distinguishing 'color' from 'brightness')
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_mean, h_std = cv2.meanStdDev(hsv[:,:,0]) # Hue: The actual color
        s_mean, s_std = cv2.meanStdDev(hsv[:,:,1]) # Saturation: Color intensity

        # 4. Grayscale for texture
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        g_mean, g_std = cv2.meanStdDev(gray)

        # Return a robust feature vector
        return np.array([
            np.log1p(area),           # Size
            g_mean[0][0],   # Brightness
            g_std[0][0],    # Contrast/Texture
            h_mean[0][0],   # Average Hue (The 'color')
            h_std[0][0],    # Hue Variance
            std_rgb[0][0],
            s_mean[0][0],   # Color Vibrancy
            mean_rgb[0][0], # Blue Mean
            mean_rgb[1][0], # Green Mean
            mean_rgb[2][0]  # Red Mean
        ])

    def predict(self, source, use_iforest=True, **kwargs):
        results = self.model(source, verbose=False, **kwargs)
        final_results = []
        
        for result in results:
            img = result.orig_img
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            
            # 1. Merge boxes
            m_boxes, m_scores = self.merge_boxes_vectorized(boxes, scores)
            
            if len(m_boxes) < 5 or not use_iforest:
                # Need a minimum number of samples for Isolation Forest to make sense
                final_results.append({"boxes": m_boxes, "scores": m_scores, "outliers": [], "orig_img": img})
                continue

            # 2. Extract Features for all merged boxes
            features = []
            for box in m_boxes:
                x1, y1, x2, y2 = box.astype(int)
                crop = img[y1:y2, x1:x2]
                features.append(self.extract_features(crop))
            
            features = np.array(features)
            scaler = RobustScaler()
            features = scaler.fit_transform(features)
            # 3. Run Isolation Forest
            iso = IsolationForest(contamination=self.contamination, random_state=42, n_estimators=300)
            # preds: 1 for inliers, -1 for outliers
            preds = iso.fit_predict(features)
            
            keep_mask = (preds == 1)
            
            final_results.append({
                "boxes": m_boxes[keep_mask],
                "scores": m_scores[keep_mask],
                "outlier_boxes": m_boxes[~keep_mask], # For visualization
                "orig_img": img
            })
            
        return final_results

# Example Usage:
# wrapper = YOLOWrapper("yolov8n.pt")
# predictions = wrapper.predict("image.jpg", conf=0.25)