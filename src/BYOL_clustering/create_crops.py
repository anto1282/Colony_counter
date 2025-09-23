import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import random
import sys
import cv2

# --- Load models ---
print("🔄 Loading models...")
model1 = YOLO("./best.pt")
model2 = YOLO("./best_overlap.pt")
print("✅ Models loaded.")

# ---------------- Helper functions ----------------

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA)*max(0, yB-yA)
    if inter==0: return 0.0
    boxAArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    return inter/float(boxAArea+boxBArea-inter)

def find_groups(boxes, threshold=0.05):
    n = len(boxes)
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            if iou(boxes[i]["xyxy"], boxes[j]["xyxy"])>threshold:
                adj[i].append(j)
                adj[j].append(i)
    visited = [False]*n
    groups = []
    def dfs(node, group):
        visited[node]=True
        group.append(node)
        for nei in adj[node]:
            if not visited[nei]:
                dfs(nei, group)
    for i in range(n):
        if not visited[i]:
            group=[]
            dfs(i, group)
            groups.append(group)
    return groups

# ----------------- Feature extraction & clustering -----------------

def extract_features_grid(image, boxes, grid_size=4):
    np_img = np.array(image)
    feats=[]
    for b in boxes:
        x, y, w, h = map(int, b["box"])
        cx, cy = x+w//2, y+h//2
        half_grid_w = min(grid_size//2, w//2)
        half_grid_h = min(grid_size//2, h//2)
        x1, x2 = max(cx-half_grid_w, x), min(cx+half_grid_w, x+w)
        y1, y2 = max(cy-half_grid_h, y), min(cy+half_grid_h, y+h)
        crop = np_img[y1:y2, x1:x2]
        if crop.size==0: feats.append([0]*6); continue
        mean_col = crop.mean(axis=(0,1))
        std_col = crop.std(axis=(0,1))
        area = w*h
        aspect = w/(h+1e-6)
        feats.append([mean_col[0], mean_col[1], mean_col[2], std_col.mean(), area, aspect])
    return np.array(feats)

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def assign_clusters(image, boxes, n_clusters=3):
    feats = extract_features_grid(image, boxes)
    feats = StandardScaler().fit_transform(feats)
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    labels = kmeans.fit_predict(feats)
    for i, b in enumerate(boxes):
        b["cluster"] = int(labels[i])
    return boxes

# ----------------- YOLO detection on tiles -----------------

def detect_on_tiles(image, tile_size=1024, overlap=100, use_model2=True, max_det=10000):
    """Detect colonies on a large image using overlapping tiles"""
    W, H = image.size
    np_image = np.array(image)
    all_boxes = []

    xs = list(range(0, W, tile_size-overlap))
    ys = list(range(0, H, tile_size-overlap))

    print(f"🔍 Tiling image into {len(xs)}x{len(ys)} patches...")

    for xi, x0 in enumerate(xs):
        for yi, y0 in enumerate(ys):
            x1 = min(x0+tile_size, W)
            y1 = min(y0+tile_size, H)
            tile = image.crop((x0, y0, x1, y1))
            results = model1(tile, imgsz=512, conf=0.01, iou=0.5, max_det=max_det)

            # adjust coordinates to original image
            for result in results:
                for box in result.boxes:
                    xyxy = box.xyxy[0].tolist()
                    abs_xyxy = [xyxy[0]+x0, xyxy[1]+y0, xyxy[2]+x0, xyxy[3]+y0]
                    all_boxes.append({"xyxy": abs_xyxy, "cls": int(box.cls[0].tolist()), "score": float(box.conf[0].tolist())})

    print(f"➡️ Total boxes before grouping: {len(all_boxes)}")

    # --- Group overlapping boxes ---
    groups = find_groups(all_boxes, threshold=0.05)
    final_boxes = []
    for gi, group in enumerate(groups):
        if len(group)==1 or not use_model2:
            final_boxes.append(all_boxes[group[0]])
        else:
            # refine with model2
            x1 = min(all_boxes[k]["xyxy"][0] for k in group)
            y1 = min(all_boxes[k]["xyxy"][1] for k in group)
            x2 = max(all_boxes[k]["xyxy"][2] for k in group)
            y2 = max(all_boxes[k]["xyxy"][3] for k in group)
            crop = np_image[int(y1):int(y2), int(x1):int(x2)]
            if crop.size==0: continue
            results2 = model2(crop, imgsz=64, conf=0.1, iou=0.5, max_det=max_det)
            for result in results2:
                for box in result.boxes:
                    xyxy = box.xyxy[0].tolist()
                    abs_xyxy = [xyxy[0]+x1, xyxy[1]+y1, xyxy[2]+x1, xyxy[3]+y1]
                    final_boxes.append({"xyxy": abs_xyxy, "cls": int(box.cls[0].tolist()), "score": float(box.conf[0].tolist())})
    print(f"✅ Final total boxes after grouping/refinement: {len(final_boxes)}")

    # Convert to standard format
    bounding_boxes=[]
    for b in final_boxes:
        x1, y1, x2, y2 = b["xyxy"]
        bounding_boxes.append({"box":[x1, y1, x2-x1, y2-y1], "label":f"colony {b['cls']}", "score":b["score"]})
    return bounding_boxes

# ----------------- Draw boxes -----------------

def draw_clustered_boxes(image, boxes, output_path="clustered_output.jpg"):
    draw = ImageDraw.Draw(image)
    try: font = ImageFont.truetype("arial.ttf", 14)
    except: font = ImageFont.load_default()
    clusters = set(b.get("cluster", 0) for b in boxes)
    colors = {c:(random.randint(0,255), random.randint(0,255), random.randint(0,255)) for c in clusters}
    for b in boxes:
        x,y,w,h = b["box"]
        cluster_id = b.get("cluster", 0)
        color = colors[cluster_id]
        draw.rectangle([x, y, x+w, y+h], outline=color, width=2)
        draw.text((x,y-10), f"C{cluster_id}", fill=color, font=font)
    image.save(output_path)
    print(f"💾 Saved clustered visualization to {output_path}")

# ----------------- Main -----------------

def extract_plate(image):
    """Detect largest circular plate and crop to it"""
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    circles = cv2.HoughCircles(
        edges, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
        param1=100, param2=30, minRadius=50, maxRadius=2000
    )

    if circles is not None:
        circles = np.uint16(np.around(circles))
        # pick largest radius
        largest_circle = max(circles[0,:], key=lambda c: c[2])
        x, y, r = largest_circle
        x1 = max(x-r, 0)
        y1 = max(y-r, 0)
        x2 = min(x+r, image.width)
        y2 = min(y+r, image.height)
        print(f"🔹 Cropping plate at x:{x1}-{x2}, y:{y1}-{y2}")
        return image.crop((x1, y1, x2, y2))
    else:
        print("⚠️ No plate detected, using full image")
        return image

# ----------------- Main -----------------

import os
if __name__=="__main__":
    if len(sys.argv)<4:
        print("Usage: python analyze.py <input_folder> <n_clusters> <output_folder>")
        sys.exit(1)

    input_folder = sys.argv[1]
    n_clusters = int(sys.argv[2])
    output_folder = sys.argv[3]

    os.makedirs(output_folder, exist_ok=True)

    # loop through all image files in the folder
    for fname in os.listdir(input_folder):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")):
            continue
        img_path = os.path.join(input_folder, fname)
        print(f"\n🔎 Processing {img_path}...")

        # load and crop plate
        image = Image.open(img_path).convert("RGB")
        
        #plate_image = extract_plate(image)

        # detect colonies
        results = detect_on_tiles(image, tile_size=1024, overlap=100, use_model2=False, max_det=10000)

        # cluster
        results = assign_clusters(image, results, n_clusters=n_clusters)

        # save visualization
        vis_path = os.path.join(output_folder, f"{os.path.splitext(fname)[0]}_clustered.jpg")
        draw_clustered_boxes(image.copy(), results, output_path=vis_path)

        # save crops
        crops_dir = os.path.join(output_folder, f"{os.path.splitext(fname)[0]}_crops")
        os.makedirs(crops_dir, exist_ok=True)

        for i, b in enumerate(results):
            x, y, w, h = map(int, b["box"])
            crop = image.crop((x, y, x+w, y+h))
            crop_path = os.path.join(crops_dir, f"{os.path.splitext(fname)[0]}_colony{i}_C{b['cluster']}.jpg")
            crop.save(crop_path)

        print(f"✅ Saved {len(results)} crops for {fname}")