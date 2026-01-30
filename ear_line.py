import cv2
import mediapipe as mp
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. ตั้งค่า ---
IMAGE_FILE = 'cat4.jpg' # <--- เปลี่ยนชื่อไฟล์รูปของคุณ
MODEL_PATH = 'efficientdet_lite0.tflite'

try:
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ObjectDetectorOptions(base_options=base_options, score_threshold=0.3)
    detector = vision.ObjectDetector.create_from_options(options)
except:
    print("ไม่เจอไฟล์โมเดล efficientdet_lite0.tflite")
    exit()

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True, max_num_faces=5, refine_landmarks=True,
    min_detection_confidence=0.1, min_tracking_confidence=0.1
)

# --- 2. จุดเป้าหมาย (ตามรูปภาพ) ---
TARGET_POINTS = {
    "FOREHEAD": 10,   # หน้าผาก (บนสุด)
    "NOSE_TIP": 1,    # ปลายจมูก
    "CHIN": 152,      # คาง (ล่างสุด)
    "EYE_L": 33,      # หางตาซ้าย
    "EYE_R": 263      # หางตาขวา
}

# --- 3. เริ่มประมวลผล ---
img = cv2.imread(IMAGE_FILE)
if img is None: print("หาไฟล์รูปไม่เจอ"); exit()

h_img, w_img, _ = img.shape
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

detection_result = detector.detect(mp_image)
found = False
for detection in detection_result.detections:
    category = detection.categories[0]
    if category.category_name in ['dog', 'cat', 'animal']:
        found = True
        bbox = detection.bounding_box
        x = int(bbox.origin_x); y = int(bbox.origin_y)
        w = int(bbox.width); h = int(bbox.height)
        
        pad = 50; x = max(0, x-pad); y = max(0, y-pad)
        w = min(w_img-x, w+pad*2); h = min(h_img-y, h+pad*2)
        
        crop_img = img[y:y+h, x:x+w]
        if crop_img.size == 0: continue
        # cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2) # ปิดกรอบเขียวจะได้ไม่บัง

        crop_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
        mesh_results = face_mesh.process(crop_rgb)
        
        if mesh_results.multi_face_landmarks:
            best_face = max(mesh_results.multi_face_landmarks, 
                            key=lambda f: (f.landmark[454].x - f.landmark[234].x))
            lm = best_face.landmark
            h_c, w_c, _ = crop_img.shape

            # ฟังก์ชันช่วยดึงพิกัด
            def get_pt(index):
                point = lm[index]
                px = int(point.x * w_c) + x
                py = int(point.y * h_c) + y
                return (px, py)

            # ดึงจุดสำคัญ
            p_10 = get_pt(TARGET_POINTS["FOREHEAD"])
            p_1 = get_pt(TARGET_POINTS["NOSE_TIP"])
            p_152 = get_pt(TARGET_POINTS["CHIN"])
            p_33 = get_pt(TARGET_POINTS["EYE_L"])
            p_263 = get_pt(TARGET_POINTS["EYE_R"])

            # === Visualization (วาดตามแบบเป๊ะๆ) ===
            
            # 1. เส้นน้ำเงิน (หน้าผาก -> จมูก)
            cv2.line(img, p_10, p_1, (255, 0, 0), 3) # Blue

            # 2. เส้นแดง (จมูก -> คาง)
            cv2.line(img, p_1, p_152, (0, 0, 255), 3) # Red

            # 3. เส้นเหลือง (หน้าผาก -> หางตา)
            cv2.line(img, p_10, p_33, (0, 255, 255), 3) # Yellow
            cv2.line(img, p_10, p_263, (0, 255, 255), 3) # Yellow

            # 4. วาดจุดสีชมพู (Pink Dots) และ ตัวเลขสีเขียว (Green Text)
            points_to_draw = [
                (p_10, "10"), (p_1, "1"), (p_152, "152"),
                (p_33, "33"), (p_263, "263")
            ]

            for pt, label in points_to_draw:
                # วาดจุดชมพู (BGR: 255, 0, 255)
                cv2.circle(img, pt, 6, (255, 0, 255), -1)
                
                # วาดตัวเลขเขียว (ขยับตำแหน่งนิดหน่อยไม่ให้ทับจุด)
                cv2.putText(img, label, (pt[0]+10, pt[1]), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

if not found: print("ไม่พบสุนัข/แมว")
cv2.imshow('Face Geometry', img)
cv2.waitKey(0)
cv2.destroyAllWindows()