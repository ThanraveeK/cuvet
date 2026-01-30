import cv2
import mediapipe as mp
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. ตั้งค่ารูปภาพ ---
IMAGE_FILE = 'D:\Coding\cuvet\cat4.jpg' # <--- ใส่ชื่อไฟล์รูปแมวของคุณตรงนี้
MODEL_PATH = 'efficientdet_lite0.tflite'

# ตั้งค่าตัวช่วยวาด
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# --- 2. โหลดโมเดล ---
# 2.1 Object Detector (หาตัวแมวก่อน)
try:
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ObjectDetectorOptions(base_options=base_options, score_threshold=0.5)
    detector = vision.ObjectDetector.create_from_options(options)
except:
    print("Error: ไม่เจอไฟล์โมเดล efficientdet_lite0.tflite")
    exit()

# 2.2 Face Mesh (พระเอกของเรา)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,       # บังคับให้ตรวจจับใหม่ทุกภาพ (สำคัญ!)
    max_num_faces=5,              # <--- เทคนิคสำคัญ: สั่งให้หามาเผื่อเยอะๆ (เผื่อมันไปเจอตา เจอจมูก)
    refine_landmarks=True,
    min_detection_confidence=0.1, # <--- ลดความมั่นใจลงต่ำสุดๆ เพื่อให้มันยอมรับหน้าแมว
    min_tracking_confidence=0.1
)

# --- 3. เริ่มทำงาน ---
img = cv2.imread(IMAGE_FILE)
if img is None:
    print("หาไฟล์รูปไม่เจอ")
    exit()

h_img, w_img, _ = img.shape
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

# ตรวจจับแมว
detection_result = detector.detect(mp_image)

found = False
for detection in detection_result.detections:
    category = detection.categories[0]
    
    if category.category_name in ['dog', 'cat', 'animal']:
        found = True
        bbox = detection.bounding_box
        x = int(bbox.origin_x); y = int(bbox.origin_y)
        w = int(bbox.width); h = int(bbox.height)
        
        # ขยายกรอบ Crop ออกนิดหน่อย (Padding) เพื่อให้เห็นหูและคางครบๆ AI จะได้มองออกว่าเป็นหน้า
        padding = 30
        x = max(0, x - padding); y = max(0, y - padding)
        w = min(w_img - x, w + padding*2); h = min(h_img - y, h + padding*2)

        # Crop ภาพ
        crop_img = img[y:y+h, x:x+w]
        if crop_img.size == 0: continue
        
        # วาดกรอบสีเขียวที่ตัวแมว
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)

        # ส่งเข้า Face Mesh
        crop_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
        mesh_results = face_mesh.process(crop_rgb)
        
        if mesh_results.multi_face_landmarks:
            
            # --- เทคนิคคัดกรอง: หาหน้า Mesh ที่ "กว้าง" ที่สุด ---
            best_idx = -1
            max_width = 0
            
            for i, face_landmarks in enumerate(mesh_results.multi_face_landmarks):
                # วัดความกว้างของหน้า Mesh นี้ (จุดซ้ายสุด vs ขวาสุด)
                # จุด 234 (แก้มซ้าย), 454 (แก้มขวา)
                xs = [lm.x for lm in face_landmarks.landmark]
                face_w = max(xs) - min(xs)
                
                # ถ้ากว้างกว่าอันเก่า และไม่กว้างเวอร์เกินไป (กรอง error)
                if face_w > max_width:
                    max_width = face_w
                    best_idx = i
            
            # ถ้าเจอหน้าที่เข้าเกณฑ์
            if best_idx != -1:
                target_face = mesh_results.multi_face_landmarks[best_idx]
                
                # วาดเฉพาะหน้าที่ดีที่สุดลงไป
                mp_drawing.draw_landmarks(
                    image=crop_img,
                    landmark_list=target_face,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                
                # เขียนเลข (Optional)
                h_c, w_c, _ = crop_img.shape
                for idx, lm in enumerate(target_face.landmark):
                    px = int(lm.x * w_c) + x
                    py = int(lm.y * h_c) + y
                    # เขียนเลขจุดเล็กๆ
                    if idx % 5 == 0: # เขียนทุก 5 จุด
                         cv2.putText(img, str(idx), (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 255), 1)

        else:
            print("ไม่เจอโครงหน้า (ลองเปลี่ยนรูป หรือปรับแสง)")

if not found:
    print("ไม่พบแมวในภาพ")

cv2.imwrite('result.jpg', img)
cv2.imshow('Cat Full Face', img)
cv2.waitKey(0)
cv2.destroyAllWindows()