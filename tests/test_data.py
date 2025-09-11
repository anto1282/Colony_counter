import cv2
import albumentations as A
import matplotlib.pyplot as plt

albu_transforms = A.Compose([
    # Geometric: simulate camera tilt/shift
    A.Perspective(scale=(0.05, 0.1), keep_size=True, p=1),
    A.Affine(
        scale=(0.95, 1.05),
        translate_percent=(0.05, 0.1),
        rotate=(-10, 10),
        shear=(-8, 8),
        p=1
    ),

    # Color augmentations
    A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=20, p=1),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1),

    # Extra realism
    A.MotionBlur(blur_limit=3, p=1),
    A.GaussNoise(var_limit=(0.1, 0.3), p=1),  # 👈 correct one
])
# -------------------------
# 2. Load an image
# -------------------------
img_path = "/work3/s203557/AGAR_DATASET_NewLayout/images/train/13336.jpg"  # 👈 change this
image = cv2.imread(img_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # convert BGR → RGB for plotting

# -------------------------
# 3. Apply augmentation
# -------------------------
augmented = albu_transforms(image=image)
aug_image = augmented["image"]

# -------------------------
# 4. Show original vs augmented
# -------------------------
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(aug_image)
plt.title("Augmented")
plt.axis("off")

plt.tight_layout()
plt.show()

# -------------------------
# 5. Optionally save the augmented image
# -------------------------
cv2.imwrite("augmented_example.jpg", cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))
print("✅ Saved augmented image as augmented_example.jpg")

