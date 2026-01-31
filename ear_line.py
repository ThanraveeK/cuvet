import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. ตั้งค่า ---
IMAGE_FILE = 'cat2.jpg' # <--- เปลี่ยนชื่อไฟล์รูปของคุณ
MODEL_PATH = 'efficientdet_lite0.tflite'

# โหลดโมเดล Object Detector
try:
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ObjectDetectorOptions(base_options=base_options, score_threshold=0.2)
    detector = vision.ObjectDetector.create_from_options(options)
except:
    print("ไม่เจอไฟล์โมเดล efficientdet_lite0.tflite")
    exit()

# โหลดโมเดล Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=3,
    refine_landmarks=True,
    min_detection_confidence=0.1,
    min_tracking_confidence=0.1
)

# --- ฟังก์ชันช่วยปรับปรุงภาพ (Pre-processing) ---
def preprocess_image(img_bgr):
    img_yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
    img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
    img_processed = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    return img_processed

# --- 2. จุดเป้าหมาย ---
TARGET_POINTS = {
    "FOREHEAD": 10, "NOSE_TIP": 1,
    "EYE_L": 33, "EYE_R": 263
}

# --- 3. เริ่มประมวลผล ---
img = cv2.imread(IMAGE_FILE)
if img is None: print("หาไฟล์รูปไม่เจอ"); exit()

h_img, w_img, _ = img.shape
# เตรียมภาพต้นฉบับสำหรับ detector
rgb_img_for_detector = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
mp_image_detector = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img_for_detector)

found_face = False
final_img = img.copy() 

# ==========================================
# PLAN A: ลองใช้ Object Detector
# ==========================================
detection_result = detector.detect(mp_image_detector)

for detection in detection_result.detections:
    bbox = detection.bounding_box
    x = int(bbox.origin_x); y = int(bbox.origin_y)
    w = int(bbox.width); h = int(bbox.height)
    pad = 50; x = max(0, x-pad); y = max(0, y-pad)
    w = min(w_img-x, w+pad*2); h = min(h_img-y, h+pad*2)
    
    crop_img = img[y:y+h, x:x+w]
    if crop_img.size == 0: continue

    crop_img_processed = preprocess_image(crop_img)
    crop_rgb_processed = cv2.cvtColor(crop_img_processed, cv2.COLOR_BGR2RGB)
    
    mesh_results = face_mesh.process(crop_rgb_processed)
    
    if mesh_results.multi_face_landmarks:
        found_face = True
        print(f"Plan A สำเร็จ: เจอหน้าในกรอบ {detection.categories[0].category_name}")
        best_face = max(mesh_results.multi_face_landmarks, 
                        key=lambda f: (f.landmark[454].x - f.landmark[234].x))
        lm = best_face.landmark
        h_c, w_c, _ = crop_img.shape
        def get_pt(index):
            return (int(lm[index].x * w_c) + x, int(lm[index].y * h_c) + y)

        # ดึงพิกัด
        p_10 = get_pt(TARGET_POINTS["FOREHEAD"])
        p_1 = get_pt(TARGET_POINTS["NOSE_TIP"])
        p_33 = get_pt(TARGET_POINTS["EYE_L"])
        p_263 = get_pt(TARGET_POINTS["EYE_R"])

        # === วาดเส้นตามแบบ (Kite Shape) ===
        # 1. เส้นน้ำเงิน (หน้าผาก -> จมูก)
        cv2.line(final_img, p_10, p_1, (255, 0, 0), 3)

        # 2. เส้นเหลือง (หน้าผาก -> ตา)
        cv2.line(final_img, p_10, p_33, (0, 255, 255), 3)
        cv2.line(final_img, p_10, p_263, (0, 255, 255), 3)

        # 3. เส้นเขียว (จมูก -> ตา)
        cv2.line(final_img, p_1, p_33, (0, 255, 0), 3)
        cv2.line(final_img, p_1, p_263, (0, 255, 0), 3)

        # วาดจุด (Optional)
        for pt in [p_10, p_1, p_33, p_263]:
            cv2.circle(final_img, pt, 5, (0, 0, 255), -1)

        break 

# ==========================================
# PLAN B: สแกน "ภาพเต็ม"
# ==========================================
if not found_face:
    print("Plan A ล้มเหลว -> กำลังใช้ Plan B...")
    img_processed = preprocess_image(img)
    rgb_img_processed = cv2.cvtColor(img_processed, cv2.COLOR_BGR2RGB)
    mesh_results = face_mesh.process(rgb_img_processed)

    if mesh_results.multi_face_landmarks:
        found_face = True
        print("Plan B สำเร็จ: เจอหน้าจากการสแกนภาพเต็ม")
        best_face = max(mesh_results.multi_face_landmarks, 
                        key=lambda f: (f.landmark[454].x - f.landmark[234].x))
        lm = best_face.landmark
        def get_pt_full(index):
            return (int(lm[index].x * w_img), int(lm[index].y * h_img))

        p_10 = get_pt_full(TARGET_POINTS["FOREHEAD"])
        p_1 = get_pt_full(TARGET_POINTS["NOSE_TIP"])
        p_33 = get_pt_full(TARGET_POINTS["EYE_L"])
        p_263 = get_pt_full(TARGET_POINTS["EYE_R"])

        # === วาดเส้นตามแบบ (Kite Shape) ===
        # 1. เส้นน้ำเงิน (หน้าผาก -> จมูก)
        cv2.line(final_img, p_10, p_1, (255, 0, 0), 3)

        # 2. เส้นเหลือง (หน้าผาก -> ตา)
        cv2.line(final_img, p_10, p_33, (0, 255, 255), 3)
        cv2.line(final_img, p_10, p_263, (0, 255, 255), 3)

        # 3. เส้นเขียว (จมูก -> ตา)
        cv2.line(final_img, p_1, p_33, (0, 255, 0), 3)
        cv2.line(final_img, p_1, p_263, (0, 255, 0), 3)

        # วาดจุด
        for pt in [p_10, p_1, p_33, p_263]:
            cv2.circle(final_img, pt, 5, (0, 0, 255), -1)
    else:
        print("Plan B ล้มเหลว: ไม่เจอหน้าเลย")

if found_face:
    cv2.imshow('Geometric Shape', final_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("ไม่สามารถ Detect ได้ครับ")