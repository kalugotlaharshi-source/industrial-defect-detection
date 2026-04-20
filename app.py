# ==========================================
# FINAL WEB DEFECT DETECTION SYSTEM
# ==========================================

from flask import Flask, render_template, request
import cv2
import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = 'static'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure static folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


# ------------------------------------------
# DEFECT DETECTION FUNCTION
# ------------------------------------------
def detect_defects(master_path, test_path):

    master = cv2.imread(master_path)
    test = cv2.imread(test_path)

    master = cv2.resize(master, (500, 500))
    test = cv2.resize(test, (500, 500))

    master_gray = cv2.cvtColor(master, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

    # CLAHE
    clahe = cv2.createCLAHE(2.0, (8,8))
    master_enh = clahe.apply(master_gray)
    test_enh = clahe.apply(test_gray)

    # Blur
    master_blur = cv2.GaussianBlur(master_enh, (5,5), 0)
    test_blur = cv2.GaussianBlur(test_enh, (5,5), 0)

    # Difference
    diff = cv2.absdiff(master_blur, test_blur)
    diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

    # Threshold
    _, thresh = cv2.threshold(diff, 90, 255, cv2.THRESH_BINARY)

    # Morphology
    kernel = np.ones((3,3), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.medianBlur(cleaned, 5)

    # Contours
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    output = test.copy()
    defect_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 1500:
            x, y, w, h = cv2.boundingRect(cnt)

            if w > 20 and h > 20:
                cv2.rectangle(output, (x,y), (x+w, y+h), (0,0,255), 2)
                defect_count += 1

    # Save result in static folder
    output_path = os.path.join(app.config['UPLOAD_FOLDER'], 'result.jpg')
    cv2.imwrite(output_path, output)

    return output_path, defect_count


# ------------------------------------------
# ROUTE
# ------------------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():

    if request.method == 'POST':

        master = request.files['master']
        test = request.files['test']

        master_path = os.path.join(app.config['UPLOAD_FOLDER'], "master.jpg")
        test_path = os.path.join(app.config['UPLOAD_FOLDER'], "test.jpg")

        master.save(master_path)
        test.save(test_path)

        result_path, count = detect_defects(master_path, test_path)

        return render_template('index.html', result=result_path, count=count)

    return render_template('index.html', result=None, count=0)


# ------------------------------------------
# RUN
# ------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)