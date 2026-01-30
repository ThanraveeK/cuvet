import cv2
import mediapipe as mp
import math
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. ตั้งค่า ---
VIDEO_PATH = 'catvid2.mp4' # <--- เปลี่ยนเป็นชื่อไฟล์วิดีโอของคุณ
OUTPUT_IMAGE = 'best_frontal_frame.jpg'
MODEL_PATH = 'efficientdet_lite0.tflite'

# โหลดโมเดล
try:
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ObjectDetectorOptions(base_options=base_options, score_threshold=0.2)
    detector = vision.ObjectDetector.create_from_options(options)
except:
    print("ไม่เจอไฟล์โมเดล efficientdet_lite0.tflite")
    exit()

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True, max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.1, min_tracking_confidence=0.1
)

# ฟังก์ชันคำนวณระยะห่าง
def calc_dist(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

# --- 2. ฟังก์ชันให้คะแนนความหน้าตรง (Score Function) ---
def calculate_frontal_score(landmarks):
    # ดึงจุดสำคัญ
    nose = landmarks[1]
    eye_l = landmarks[33]
    eye_r = landmarks[263]
    forehead = landmarks[10]
    chin = landmarks[152]

    # 1. Yaw Score (ความสมมาตรซ้ายขวา) - ยิ่งน้อยยิ่งดี
    dist_nose_l = calc_dist(nose, eye_l)
    dist_nose_r = calc_dist(nose, eye_r)
    yaw_score = abs(dist_nose_l - dist_nose_r)

    # 2. Roll Score (ความเอียงคอ) - ยิ่งน้อยยิ่งดี
    roll_score = abs(eye_l.y - eye_r.y)

    # 3. Pitch Check (เช็คก้มเงย - ตามไอเดียคุณ)
    blue_line = calc_dist(forehead, nose)
    red_line = calc_dist(nose, chin)
    
    # ถ้าคางสั้นจู๋ (ก้มหน้ากิน) red_line จะน้อยมาก -> ให้คะแนนแย่ๆ (Infinity)
    if red_line < 0.01: 
        pitch_penalty = 1000 
    else:
        # เราอยากได้ภาพที่เห็นคางชัดๆ คือ ratio สมดุล (ประมาณ 0.8 - 1.5 แล้วแต่พันธุ์)
        # แต่เพื่อความง่าย แค่มี red_line ยาวๆ ก็ถือว่าดีแล้ว
        pitch_penalty = 1 / (red_line + 0.001) # ยิ่ง red_line ยาว penalty ยิ่งน้อย

    # รวมคะแนน (Weighted Sum)
    # ให้ความสำคัญกับความสมมาตร (Yaw) มากที่สุด
    total_score = (yaw_score * 2.0) + (roll_score * 1.0) + (pitch_penalty * 0.1)
    
    return total_score, (blue_line, red_line)

# --- 3. เริ่มประมวลผลวิดีโอ ---
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened(): print("เปิดไฟล์วิดีโอไม่ได้"); exit()

best_score = float('inf') # คะแนนเริ่มต้น (ยิ่งน้อยยิ่งดี)
best_frame = None
best_ratio = (0, 0)
frame_count = 0

print("กำลังสแกนวิดีโอ... (อาจใช้เวลาสักพัก)")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    
    frame_count += 1
    # ข้ามเฟรมบ้างเพื่อความเร็ว (เช็คทุกๆ 5 เฟรม)
    if frame_count % 5 != 0: continue 

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # 1. หาตัวแมวก่อน (Fallback logic แบบเดิม)
    detection_result = detector.detect(mp_image)
    
    face_landmarks_found = None
    
    # Plan A: หาจาก crop
    for detection in detection_result.detections:
        bbox = detection.bounding_box
        bx, by, bw, bh = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
        pad = 50
        bx = max(0, bx-pad); by = max(0, by-pad)
        bw = min(w-bx, bw+pad*2); bh = min(h-by, bh+pad*2)
        
        crop_img = frame[by:by+bh, bx:bx+bw]
        if crop_img.size == 0: continue
        crop_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
        
        mesh_res = face_mesh.process(crop_rgb)
        if mesh_res.multi_face_landmarks:
            # ปรับพิกัดกลับเป็นภาพใหญ่
            raw_lm = mesh_res.multi_face_landmarks[0].landmark
            class L: pass
            landmarks_fixed = []
            for p in raw_lm:
                obj = L()
                obj.x = (p.x * bw + bx) / w # Normalize กลับไปเทียบกับภาพใหญ่
                obj.y = (p.y * bh + by) / h
                landmarks_fixed.append(obj)
            face_landmarks_found = landmarks_fixed
            break

    # Plan B: หาจากภาพเต็ม
    if not face_landmarks_found:
        mesh_res = face_mesh.process(rgb_frame)
        if mesh_res.multi_face_landmarks:
            face_landmarks_found = mesh_res.multi_face_landmarks[0].landmark

    # 2. ให้คะแนนเฟรมนี้
    if face_landmarks_found:
        score, lines = calculate_frontal_score(face_landmarks_found)
        
        # ถ้าคะแนนดีกว่า (น้อยกว่า) สถิติเก่า ให้จำเฟรมนี้ไว้
        if score < best_score:
            best_score = score
            best_frame = frame.copy()
            best_ratio = lines
            print(f"เจอเฟรมที่ดีกว่า! เฟรมที่ {frame_count} (Score: {score:.4f})")

cap.release()

# --- 4. บันทึกผลลัพธ์ ---
if best_frame is not None:
    # วาดข้อมูลลงบนภาพ
    """cv2.putText(best_frame, f"Best Frame Detected", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(best_frame, f"Blue: {best_ratio[0]:.2f} / Red: {best_ratio[1]:.2f}", (20, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)"""
    
    cv2.imwrite(OUTPUT_IMAGE, best_frame)
    print(f"บันทึกภาพที่ดีที่สุดเรียบร้อย: {OUTPUT_IMAGE}")
    
    # แสดงผล
    cv2.imwrite('pic.jpg', best_frame)
    cv2.imshow('Best Frame', best_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("ไม่เจอหน้าแมวในวิดีโอเลย")

