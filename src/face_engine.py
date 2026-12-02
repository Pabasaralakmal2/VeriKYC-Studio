import os, cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YUNET_PATH = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(BASE_DIR, "models", "face_recognition_sface_2021dec.onnx")

class FaceEngine:
    def __init__(self):
        if not os.path.exists(YUNET_PATH) or not os.path.exists(SFACE_PATH):
            raise FileNotFoundError("Missing ONNX models in models/ folder.")
        self.detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), score_threshold=0.7, nms_threshold=0.3, top_k=5000)
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

    def process_image(self, image_bgr):
        h, w, _ = image_bgr.shape
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image_bgr)
        if faces is None or len(faces) == 0:
            return None, None, 0.0, "No face detected. Face the camera directly in even lighting."
        if len(faces) > 1:
            return None, None, 0.0, f"Multiple faces ({len(faces)}) detected. Only one person may be in frame."
        face = faces[0]
        det_conf = float(face[14])
        annotated = image_bgr.copy()
        x, y, bw, bh = map(int, face[:4])
        t = max(2, int(min(w, h) / 240))
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (20, 184, 166), t)
        for (lx, ly) in face[4:14].reshape((5, 2)).astype(int):
            cv2.circle(annotated, (lx, ly), max(4, t + 1), (245, 158, 11), -1)
        aligned = self.recognizer.alignCrop(image_bgr, face)
        emb = self.recognizer.feature(aligned)
        return emb, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), round(det_conf, 4), "OK"

    def compare(self, emb1, emb2, high_thresh=0.42, low_thresh=0.28):
        cos_s = float(self.recognizer.match(emb1, emb2, cv2.FaceRecognizerSF_FR_COSINE))
        l2_d = float(self.recognizer.match(emb1, emb2, cv2.FaceRecognizerSF_FR_NORM_L2))
        if cos_s >= high_thresh: return round(cos_s, 4), round(l2_d, 4), "MATCH", "SUGGESTED MATCH"
        if cos_s >= low_thresh: return round(cos_s, 4), round(l2_d, 4), "REVIEW", "HUMAN REVIEW BAND"
        return round(cos_s, 4), round(l2_d, 4), "NO_MATCH", "NO MATCH / RETRY"
