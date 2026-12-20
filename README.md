# 🐱 Cat Facial Landmark Detection & Best Frontal Frame Extractor

โปรเจกต์ Computer Vision สำหรับตรวจจับใบหน้า วางโครงร่างจุดสำคัญ (Facial Landmarks) และคัดเลือกเฟรมภาพหน้าตรงที่ดีที่สุดจากวิดีโอของแมว (และสัตว์เลี้ยง) โดยประยุกต์ใช้โมเดล **EfficientDet-Lite0** ร่วมกับ **MediaPipe Face Mesh** และ **OpenCV**

---

## 🎯 Project Overview

* **Challenge:** โมเดลตรวจจับจุดสำคัญบนใบหน้าทั่วไป (เช่น MediaPipe Face Mesh) ถูกเทรนมาสำหรับใบหน้ามนุษย์เป็นหลัก ทำให้การนำไปใช้กับใบหน้าแมวโดยตรงมักตรวจจับไม่เจอหรือได้ตำแหน่งคลาดเคลื่อน
* **Solution:** ออกแบบ **Two-Stage Detection Pipeline** ที่ใช้ Object Detector ค้นหาและตัดกรอบ (Crop) บริเวณตัวแมวก่อน พร้อมเทคนิคปรับปรุงคุณภาพภาพ (Histogram Equalization) และการคัดกรองโครงหน้าที่มีความกว้างสมเหตุสมผลที่สุด รวมถึงพัฒนาอัลกอริทึมคำนวณคะแนนความสมมาตร (**Yaw / Roll / Pitch**) เพื่อดึงภาพหน้าตรงที่สมบูรณ์ที่สุดออกจากไฟล์วิดีโอโดยอัตโนมัติ

---

## ✨ Key Features & Techniques

1. **Two-Stage Detection with Fallback Strategy (`ear_line.py`, `vidtopic.py`)**
   * **Plan A (Object-First Crop):** ใช้ `efficientdet_lite0.tflite` ตรวจจับตำแหน่งสัตว์เลี้ยงและขยายกรอบ (Padding) เพื่อส่งเข้า MediaPipe Face Mesh
   * **Plan B (Full-Frame Fallback):** หาก Plan A ไม่พบใบหน้า ระบบจะสลับไปสแกนภาพเต็มเฟรมโดยอัตโนมัติ
2. **Image Preprocessing & Landmark Filtering (`ear_line.py`, `main.py`)**
   * ปรับสมดุลแสงและคอนทราสต์ด้วย **YUV Histogram Equalization** เพื่อช่วยให้ตรวจจับโครงหน้าแมวได้แม่นยำขึ้น
   * ปรับค่า `min_detection_confidence` และคัดเลือก Face Mesh ที่กว้างที่สุดเพื่อลด False Positives
3. **Geometric Facial Mapping (`ear_line.py`)**
   * เชื่อมจุดสำคัญ 4 ตำแหน่ง (หน้าผาก, ปลายจมูก, หางตาซ้าย, หางตาขวา) เป็นรูปทรงเรขาคณิต (Kite Shape) สำหรับใช้วิเคราะห์สัดส่วนใบหน้า
4. **Automated Best Frontal Frame Extraction (`vidtopic.py`)**
   * สแกนวิดีโอและคำนวณคะแนนความหน้าตรง (`calculate_frontal_score`) จาก 3 แกนหลัก:
     * **Yaw Score:** วัดความสมมาตรซ้าย–ขวาจากระยะห่างระหว่างจมูกถึงดวงตาทั้งสองข้าง
     * **Roll Score:** วัดความเอียงของศีรษะจากระดับความสูงของดวงตาซ้าย–ขวา
     * **Pitch Penalty:** ตรวจสอบการก้ม–เงยจากสัดส่วนระยะหน้าผาก–จมูก และจมูก–คาง
   * บันทึกเฟรมที่ได้คะแนนดีที่สุด (ค่าน้อยที่สุด) ออกมาเป็นไฟล์ภาพอัตโนมัติ (`best_frontal_frame.jpg`)

---

## 🛠️ Tech Stack

* **Language:** Python
* **Computer Vision:** OpenCV (`cv2`), MediaPipe (Tasks Object Detector & Face Mesh)
* **Pre-trained Model:** TensorFlow Lite (`efficientdet_lite0.tflite`)
* **Math & Processing:** NumPy, Math

---

## 📂 Project Structure

```text
.
├── vidtopic.py                # สคริปต์หลักสำหรับสแกนวิดีโอและคัดเลือกเฟรมหน้าตรงที่ดีที่สุด
├── ear_line.py                # ตรวจจับใบหน้าแบบ Plan A/B พร้อมปรับแสงและวาดเส้นเรขาคณิต (Kite Shape)
├── main.py                    # ตรวจจับแมวและวาดโครงสร้าง Face Mesh Tesselation + เลขจุด Landmark
├── test.py                    # สคริปต์ทดสอบ Face Mesh (รองรับทั้งคนและสัตว์) พร้อมคำนวณระยะการลืมตา
├── test_lib.py                # สคริปต์ทดสอบไลบรารี MediaPipe Face Mesh เบื้องต้น (ภาพนิ่ง & เว็บแคม)
├── efficientdet_lite0.tflite  # โมเดล Object Detection สำหรับหาตำแหน่งสัตว์เลี้ยง
├── cat.jpeg / cat2.jpg        # ภาพแมวตัวอย่างสำหรับทดสอบ
└── human2.jpg                 # ภาพบุคคลตัวอย่างสำหรับทดสอบ
```

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install opencv-python mediapipe numpy
```

### 2. Run Scripts
* **คัดเลือกภาพหน้าตรงที่ดีที่สุดจากวิดีโอ:**
  แก้ไขชื่อไฟล์วิดีโอในตัวแปร `VIDEO_PATH` ภายใน `vidtopic.py` แล้วรัน:
  ```bash
  python vidtopic.py
  ```
* **วิเคราะห์โครงสร้างเรขาคณิตบนใบหน้าจากภาพนิ่ง:**
  ```bash
  python ear_line.py
  ```
* **แสดง Face Mesh Tesselation บนภาพแมว:**
  ```bash
  python main.py
  ```

---

## 💡 Future Improvements
* พัฒนาหรือ Fine-tune โมเดล Keypoint Detection สำหรับใบหน้าแมวโดยเฉพาะ (เช่น CatFLW / Animal Pose) เพื่อเพิ่มความแม่นยำในมุมเอียงหรือสายพันธุ์ที่หลากหลาย
* เพิ่มการรับค่า Input ผ่าน Command-line Arguments (`argparse`) แทนการแก้ Path ในโค้ดโดยตรง และรองรับการประมวลผลวิดีโอแบบ Batch
