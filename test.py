import cv2
import mediapipe as mp
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. ตั้งค่า (Configuration) ---
IMAGE_FILE = 'human2.jpg'   # <--- เปลี่ยนเป็นชื่อไฟล์ของคุณ
MODEL_PATH = 'efficientdet_lite0.tflite' 

# ตั้งค่าตัวช่วยวาด (Drawing Utils)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# --- 2. โหลดโมเดล (Load Models) ---
try:
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ObjectDetectorOptions(base_options=base_options, score_threshold=0.5)
    detector = vision.ObjectDetector.create_from_options(options)
except Exception as e:
    print(f"Error: ไม่เจอไฟล์โมเดล '{MODEL_PATH}'")
    exit()

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def calculate_distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

# จุดตา (Mapping ของคน)
KEY_POINTS = {
    "LEFT_EYE_TOP": 159,
    "LEFT_EYE_BOTTOM": 145
}

# --- 3. เริ่มทำงาน (Process) ---
print(f"กำลังประมวลผลภาพ: {IMAGE_FILE} ...")
img = cv2.imread(IMAGE_FILE)

if img is None:
    print(f"Error: หาไฟล์รูปไม่เจอ!")
    exit()

h_img, w_img, _ = img.shape
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

# ตรวจจับวัตถุ
detection_result = detector.detect(mp_image)
found_object = False

for detection in detection_result.detections:
    category = detection.categories[0]

    # *** แก้ไข 1: เพิ่ม 'person' เข้าไปเพื่อให้รองรับรูปคนด้วย ***
    if category.category_name in ['dog', 'cat', 'animal', 'person']:
        found_object = True
        bbox = detection.bounding_box
        x = int(bbox.origin_x); y = int(bbox.origin_y)
        w = int(bbox.width); h = int(bbox.height)
        
        # วาดกรอบ
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img, category.category_name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Crop ภาพ
        x = max(0, x); y = max(0, y)
        w = min(w, w_img - x); h = min(h, h_img - y)
        crop_img = img[y:y+h, x:x+w] # crop_img คือตัวแปรเดียวกับ img (Reference)
        
        if crop_img.size == 0: continue

        # ส่งเข้า Face Mesh
        crop_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
        mesh_results = face_mesh.process(crop_rgb)
        
        if mesh_results.multi_face_landmarks:
            for face_landmarks in mesh_results.multi_face_landmarks:
                
                # --- A. วาดโครงสร้างเส้นทั้งหน้า (Tesselation) ---
                # วาดลงบน crop_img จะไปปรากฏบน img ใหญ่ด้วย
                mp_drawing.draw_landmarks(
                    image=crop_img,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )

                # --- B. คำนวณตา (เหมือนเดิม) ---
                lm = face_landmarks.landmark
                p_top = lm[KEY_POINTS["LEFT_EYE_TOP"]]
                p_bot = lm[KEY_POINTS["LEFT_EYE_BOTTOM"]]
                eye_openness = calculate_distance(p_top, p_bot)
                cv2.putText(img, f"Eye: {eye_openness:.3f}", (x, y + h + 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # --- C. วาดเลขทุกจุด (Visualization) ---
                h_crop, w_crop, _ = crop_img.shape
                
                for idx, point in enumerate(face_landmarks.landmark):
                    # แปลงพิกัด
                    px = int(point.x * w_crop) + x
                    py = int(point.y * h_crop) + y
                    
                    # 1. วาดจุดเล็กๆ สีเหลือง
                    cv2.circle(img, (px, py), 1, (0, 255, 255), -1)
                    
                    # 2. เขียนเลขกำกับ (ทุกจุด!)
                    # *** แก้ไข 2: เอาเงื่อนไข % 5 ออก และลดขนาด Font เหลือ 0.25 ***
                    cv2.putText(img, str(idx), (px, py), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 255), 1)

        else:
            print(f"เจอ {category.category_name} แต่จับหน้าไม่ได้")

if not found_object:
    print("ไม่พบ สุนัข/แมว/คน ในภาพนี้")

cv2.imshow('Full Face Mesh Analysis', img)
print("กดปุ่มใดก็ได้เพื่อปิด...")
cv2.waitKey(0)
cv2.destroyAllWindows()