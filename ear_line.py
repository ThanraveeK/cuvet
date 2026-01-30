import cv2
import mediapipe as mp
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. ตั้งค่า ---
IMAGE_FILE = 'cat3.jpg' # <--- ชื่อไฟล์รูป
MODEL_PATH = 'efficientdet_lite0.tflite'

# โหลดโมเดล Object Detector
try:
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    # ลดความมั่นใจลงเหลือ 0.2 เพื่อให้จับวัตถุได้ง่ายขึ้น
    options = vision.ObjectDetectorOptions(base_options=base_options, score_threshold=0.2)
    detector = vision.ObjectDetector.create_from_options(options)
except:
    print("ไม่เจอไฟล์โมเดล efficientdet_lite0.tflite")
    exit()

# โหลดโมเดล Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True, 
    max_num_faces=3, # หาเผื่อไว้
    refine_landmarks=True,
    min_detection_confidence=0.1, # ต่ำสุดๆ เพื่อให้ยอมรับหน้าแมว
    min_tracking_confidence=0.1
)

# --- 2. จุดเป้าหมาย ---
TARGET_POINTS = {
    "FOREHEAD": 10, "NOSE_TIP": 1, "CHIN": 152,
    "EYE_L": 33, "EYE_R": 263
}

# --- 3. เริ่มประมวลผล ---
img = cv2.imread(IMAGE_FILE)
if img is None: print("หาไฟล์รูปไม่เจอ"); exit()

h_img, w_img, _ = img.shape
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

# ตัวแปรเช็คว่าเจอหน้าไหม
found_face = False

# ==========================================
# PLAN A: ลองใช้ Object Detector (หาตัวก่อน)
# ==========================================
detection_result = detector.detect(mp_image)

# วนลูปดูทุกอย่างที่เจอ (ไม่สนว่าเป็นแมวหรือไม่)
for detection in detection_result.detections:
    bbox = detection.bounding_box
    
    # Crop ภาพ
    x = int(bbox.origin_x); y = int(bbox.origin_y)
    w = int(bbox.width); h = int(bbox.height)
    pad = 50; x = max(0, x-pad); y = max(0, y-pad)
    w = min(w_img-x, w+pad*2); h = min(h_img-y, h+pad*2)
    
    crop_img = img[y:y+h, x:x+w]
    if crop_img.size == 0: continue

    crop_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
    mesh_results = face_mesh.process(crop_rgb)
    
    if mesh_results.multi_face_landmarks:
        found_face = True
        print(f"Plan A สำเร็จ: เจอหน้าในกรอบ Object (Category: {detection.categories[0].category_name})")
        
        # เลือกหน้าที่ดีที่สุด
        best_face = max(mesh_results.multi_face_landmarks, 
                        key=lambda f: (f.landmark[454].x - f.landmark[234].x))
        
        # ฟังก์ชันวาด (Helper)
        lm = best_face.landmark
        h_c, w_c, _ = crop_img.shape
        def get_pt(index):
            return (int(lm[index].x * w_c) + x, int(lm[index].y * h_c) + y)

        # --- วาดกราฟิก ---
        p_10 = get_pt(TARGET_POINTS["FOREHEAD"])
        p_1 = get_pt(TARGET_POINTS["NOSE_TIP"])
        p_152 = get_pt(TARGET_POINTS["CHIN"])
        p_33 = get_pt(TARGET_POINTS["EYE_L"])
        p_263 = get_pt(TARGET_POINTS["EYE_R"])

        cv2.line(img, p_10, p_1, (255, 0, 0), 3) # น้ำเงิน
        cv2.line(img, p_1, p_152, (0, 0, 255), 3) # แดง
        cv2.line(img, p_10, p_33, (0, 255, 255), 3) # เหลือง
        cv2.line(img, p_10, p_263, (0, 255, 255), 3) # เหลือง

        points_to_draw = [(p_10, "10"), (p_1, "1"), (p_152, "152"), (p_33, "33"), (p_263, "263")]
        for pt, label in points_to_draw:
            cv2.circle(img, pt, 6, (255, 0, 255), -1)
            cv2.putText(img, label, (pt[0]+10, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

# ==========================================
# PLAN B: ถ้า Plan A ไม่เวิร์ค ให้สแกน "ภาพเต็ม"
# ==========================================
if not found_face:
    print("Plan A ล้มเหลว -> กำลังใช้ Plan B (สแกนทั้งภาพ)...")
    mesh_results = face_mesh.process(rgb_img) # ส่งภาพเต็มไปเลย

    if mesh_results.multi_face_landmarks:
        found_face = True
        print("Plan B สำเร็จ: เจอหน้าจากการสแกนภาพเต็ม")
        
        best_face = max(mesh_results.multi_face_landmarks, 
                        key=lambda f: (f.landmark[454].x - f.landmark[234].x))
        
        # ฟังก์ชันวาด (สำหรับภาพเต็ม ไม่ต้องบวก offset x,y)
        lm = best_face.landmark
        def get_pt_full(index):
            return (int(lm[index].x * w_img), int(lm[index].y * h_img))

        # --- วาดกราฟิก ---
        p_10 = get_pt_full(TARGET_POINTS["FOREHEAD"])
        p_1 = get_pt_full(TARGET_POINTS["NOSE_TIP"])
        p_152 = get_pt_full(TARGET_POINTS["CHIN"])
        p_33 = get_pt_full(TARGET_POINTS["EYE_L"])
        p_263 = get_pt_full(TARGET_POINTS["EYE_R"])

        cv2.line(img, p_10, p_1, (255, 0, 0), 3)
        cv2.line(img, p_1, p_152, (0, 0, 255), 3)
        cv2.line(img, p_10, p_33, (0, 255, 255), 3)
        cv2.line(img, p_10, p_263, (0, 255, 255), 3)

        points_to_draw = [(p_10, "10"), (p_1, "1"), (p_152, "152"), (p_33, "33"), (p_263, "263")]
        for pt, label in points_to_draw:
            cv2.circle(img, pt, 6, (255, 0, 255), -1)
            cv2.putText(img, label, (pt[0]+10, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        print("Plan B ล้มเหลว: ไม่เจอหน้าแมวเลย (ลองปรับแสง หรือถ่ายมุมใหม่)")

if found_face:
    cv2.imshow('Final Result', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("เสียใจด้วยครับ ไม่สามารถ Detect ได้จริงๆ")