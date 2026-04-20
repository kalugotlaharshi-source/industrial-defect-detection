# ==========================================
# INDUSTRIAL DEFECT DETECTION (FINAL FIXED)
# ==========================================

import cv2
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1. LOAD IMAGES
# -----------------------------
master_path = input("Enter MASTER image path: ")
test_path = input("Enter TEST image path: ")

master = cv2.imread(master_path)
test = cv2.imread(test_path)

if master is None or test is None:
    print("❌ Error loading images")
    exit()

# Resize
master = cv2.resize(master, (500, 500))
test = cv2.resize(test, (500, 500))

# Convert to grayscale
master_gray = cv2.cvtColor(master, cv2.COLOR_BGR2GRAY)
test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

# -----------------------------
# 2. ENHANCEMENT (CLAHE)
# -----------------------------
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
master_enh = clahe.apply(master_gray)
test_enh = clahe.apply(test_gray)

# -----------------------------
# 3. NOISE REDUCTION
# -----------------------------
master_blur = cv2.GaussianBlur(master_enh, (5,5), 0)
test_blur = cv2.GaussianBlur(test_enh, (5,5), 0)

# -----------------------------
# 4. DIFFERENCE (CLEAN)
# -----------------------------
diff = cv2.absdiff(master_blur, test_blur)

# Normalize (clean visibility)
diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

# -----------------------------
# 5. THRESHOLD (STRICT)
# -----------------------------
_, thresh = cv2.threshold(diff, 90, 255, cv2.THRESH_BINARY)

# -----------------------------
# 6. MORPHOLOGY + SMOOTHING
# -----------------------------
kernel = np.ones((3,3), np.uint8)

cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

# Smooth edges
cleaned = cv2.medianBlur(cleaned, 5)

# -----------------------------
# 7. FIND DEFECT REGIONS
# -----------------------------
contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

output = test.copy()
defect_count = 0

for cnt in contours:
    area = cv2.contourArea(cnt)

    # Strong filtering to avoid false detection
    if area > 1500:
        x, y, w, h = cv2.boundingRect(cnt)

        # Ignore thin lines / edges
        if w > 20 and h > 20:
            cv2.rectangle(output, (x,y), (x+w, y+h), (0,0,255), 2)
            defect_count += 1

print(f"🔍 Defects Detected: {defect_count}")

# -----------------------------
# 8. VISUALIZATION
# -----------------------------
plt.figure(figsize=(12,8))

# Master
plt.subplot(2,3,1)
plt.imshow(cv2.cvtColor(master, cv2.COLOR_BGR2RGB))
plt.title("Master Image")
plt.axis('off')

# Test
plt.subplot(2,3,2)
plt.imshow(cv2.cvtColor(test, cv2.COLOR_BGR2RGB))
plt.title("Test Image")
plt.axis('off')

# Difference (clean grayscale)
plt.subplot(2,3,3)
plt.imshow(diff, cmap='gray')
plt.title("Difference")
plt.axis('off')

# Threshold
plt.subplot(2,3,4)
plt.imshow(thresh, cmap='gray', vmin=0, vmax=255)
plt.title("Threshold")
plt.axis('off')

# Cleaned
plt.subplot(2,3,5)
plt.imshow(cleaned, cmap='gray', vmin=0, vmax=255)
plt.title("Cleaned Defects")
plt.axis('off')

# Final Output
plt.subplot(2,3,6)
plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
plt.title(f"Detected Defects = {defect_count}")
plt.axis('off')

plt.tight_layout()
plt.show()