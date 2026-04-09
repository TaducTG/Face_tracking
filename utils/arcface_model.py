from insightface.app import FaceAnalysis
import numpy as np
import cv2

class ArcFaceHelper:
    def __init__(self):
        # Khởi tạo FaceAnalysis nhưng chúng ta sẽ lấy riêng model recognition
        self.app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        
        # Trích xuất riêng model nhận diện (thường là model 'w600k_r50' hoặc tương đương)
        self.rec_model = self.app.models['recognition']
        print("--- Khởi tạo ArcFace và Rec-Model thành công ---")

    def get_embedding(self, aligned_face):
        try:
            if aligned_face.shape[0] != 112 or aligned_face.shape[1] != 112:
                aligned_face = cv2.resize(aligned_face, (112, 112))

            # Trích xuất đặc trưng
            embedding = self.rec_model.get_feat(aligned_face) # Kết quả thường là (1, 512)
            
            # --- SỬA TẠI ĐÂY: Làm phẳng vector về (512,) ---
            embedding = embedding.flatten() 
            
            # Chuẩn hóa vector
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding
        except Exception as e:
            print(f"Lỗi trích xuất embedding: {e}")
            return None

    def compute_similarity(self, feat1, feat2):
        # Đảm bảo cả hai đều là mảng phẳng trước khi nhân vô hướng
        f1 = feat1.flatten()
        f2 = feat2.flatten()
        return float(np.dot(f1, f2))