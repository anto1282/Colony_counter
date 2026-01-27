import os
import cv2
import glob
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from ultralytics import YOLO
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

class BICGMMBenchmark:
    def __init__(self, model_path, data_dir, iou_thresh=0.4, outlier_percentile=2):
        self.model = YOLO(model_path)
        self.data_dir = data_dir
        self.iou_thresh = iou_thresh
        self.outlier_percentile = outlier_percentile
        self.img_val_dir = os.path.join(data_dir, "images", "val")
        self.lbl_val_dir = os.path.join(data_dir, "labels", "val")

    def merge_boxes_vectorized(self, boxes, scores):
        if len(boxes) == 0: return boxes, scores
        boxes, scores = boxes.copy(), scores.copy()
        merged_boxes, merged_scores = [], []
        while len(boxes) > 0:
            idx = np.argmax(scores)
            base_box, base_score = boxes[idx], scores[idx]
            to_merge_idx = [idx]
            for i in range(len(boxes)):
                if i != idx:
                    x1, y1 = max(base_box[0], boxes[i][0]), max(base_box[1], boxes[i][1])
                    x2, y2 = min(base_box[2], boxes[i][2]), min(base_box[3], boxes[i][3])
                    inter = max(0, x2 - x1) * max(0, y2 - y1)
                    area_a = (base_box[2]-base_box[0])*(base_box[3]-base_box[1])
                    area_b = (boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1])
                    union = area_a + area_b - inter
                    if inter / union > self.iou_thresh: to_merge_idx.append(i)
            merged_boxes.append(np.mean(boxes[to_merge_idx], axis=0))
            merged_scores.append(base_score)
            mask = np.ones(len(boxes), dtype=bool); mask[to_merge_idx] = False
            boxes, scores = boxes[mask], scores[mask]
        return np.array(merged_boxes), np.array(merged_scores)

    def extract_features(self, crop):
        if crop.size == 0 or crop.shape[0] < 3: return np.zeros(11)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        
        # Geometry
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circularity = 0
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0: circularity = (4 * np.pi * cv2.contourArea(cnt)) / (perimeter ** 2)

        # Global Color & Texture
        h_m, s_m, v_m = cv2.meanStdDev(hsv)[0].flatten()
        tex = cv2.meanStdDev(gray)[1].flatten()[0]
        edges = cv2.Canny(gray, 100, 200)
        e_dens = np.sum(edges > 0) / (crop.shape[0]*crop.shape[1] + 1e-7)

        # Center Profile (3x3 patch)
        my, mx = hsv.shape[0]//2, hsv.shape[1]//2
        c_h, c_s, c_v = np.mean(hsv[my-1:my+2, mx-1:mx+2], axis=(0,1))

        return np.array([crop.shape[0]*crop.shape[1], circularity, h_m, s_m, v_m, tex, e_dens, c_h, c_s, c_v, abs(h_m - c_h)])

    def find_best_gmm(self, features_scaled):
        """Uses BIC to find the optimal number of clusters (1 to 3)."""
        n_samples = features_scaled.shape[0]
        # Avoid trying more clusters than we have samples
        max_k = min(4, n_samples // 4) 
        max_k = 1
        if max_k < 2: return GaussianMixture(n_components=1, random_state=42).fit(features_scaled)

        bics = []
        models = []
        for k in range(1, max_k):
            gm = GaussianMixture(n_components=k, random_state=42).fit(features_scaled)
            bics.append(gm.bic(features_scaled))
            models.append(gm)
        
        return models[np.argmin(bics)]

    def run(self, batch_size=32):
        img_files = sorted(glob.glob(os.path.join(self.img_val_dir, "*.*")))
        img_files = [f for f in img_files if f.lower().endswith(('.png', '.jpg'))]
        
        raw_errs, gmm_errs, visuals = [], [], []

        for i in tqdm(range(0, len(img_files), batch_size), desc="BIC-GMM Benchmark"):
            batch_paths = img_files[i : i + batch_size]
            results = self.model(batch_paths, conf=0.08, verbose=False)

            for j, res in enumerate(results):
                lbl_path = os.path.join(self.lbl_val_dir, os.path.basename(batch_paths[j]).rsplit('.', 1)[0] + ".txt")
                gt = len(open(lbl_path).readlines()) if os.path.exists(lbl_path) else 0
                
                m_boxes, m_scores = self.merge_boxes_vectorized(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())
                best_gm = 1
                if len(m_boxes) > 10:
                    feats = np.array([self.extract_features(res.orig_img[int(b[1]):int(b[3]), int(b[0]):int(b[2])]) for b in m_boxes])
                    feats_s = StandardScaler().fit_transform(feats)
                    
                    # Optimal GMM Selection
                    best_gm = self.find_best_gmm(feats_s)
                    scores = best_gm.score_samples(feats_s)
                    
                    # Thresholding
                    thresh = np.percentile(scores, self.outlier_percentile)
                    keep = scores > thresh
                    final_boxes, outlier_boxes = m_boxes[keep], m_boxes[~keep]
                else:
                    final_boxes, outlier_boxes = m_boxes, np.array([])

                raw_errs.append(abs(len(m_boxes) - gt))
                gmm_errs.append(abs(len(final_boxes) - gt))

                if i == 0 and len(visuals) < 8 and len(m_boxes) > 10:
                    visuals.append({'img': res.orig_img, 'kept': final_boxes, 'out': outlier_boxes, 'gt': gt, 'y': len(m_boxes), 'f': len(final_boxes), 'k': getattr(best_gm, 'n_components', 1)})

            if i == 0: self.plot_visuals(visuals, "early_bic_gmm_check.png")

        print(f"\nMAE (YOLO+Merge): {np.mean(raw_errs):.3f}")
        print(f"MAE (BIC-GMM):    {np.mean(gmm_errs):.3f}")
        improvement = (np.mean(raw_errs) - np.mean(gmm_errs)) / np.mean(raw_errs) * 100
        print(f"Improvement:      {improvement:.2f}%")

    def plot_visuals(self, visuals, filename):
        fig, axes = plt.subplots(len(visuals), 1, figsize=(15, 10*len(visuals)))
        for i, v in enumerate(visuals):
            ax = axes[i] if len(visuals) > 1 else axes
            ax.imshow(cv2.cvtColor(v['img'], cv2.COLOR_BGR2RGB))
            for b in v['kept']: ax.add_patch(plt.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, color='lime', lw=1))
            for b in v['out']: ax.add_patch(plt.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, color='red', lw=2, ls='--'))
            ax.set_title(f"GT: {v['gt']} | YOLO: {v['y']} | BIC-GMM: {v['f']} (Detected Populations: {v['k']})")
            ax.axis('off')
        plt.tight_layout(); plt.savefig(filename); plt.close()

if __name__ == "__main__":
    tester = BICGMMBenchmark(
        model_path='/zhome/b6/d/154958/Colony_counter/models/curriculum_trained/yolo9c.pt', 
        data_dir='/work3/s203557/AGAR_DATASET_NewLayout',
        outlier_percentile=0.5 # Adjust based on your 98% accuracy assumption
    )
    tester.run(batch_size=32)