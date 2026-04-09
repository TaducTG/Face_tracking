import tkinter as tk
from tkinter import messagebox, simpledialog
import cv2
import os
import pickle
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading
import time # Thêm thư viện time
from utils.face_processor import align_face
from utils.arcface_model import ArcFaceHelper
from utils.translate import draw_vietnamese_text

model_path = 'YOLOv8_Face_Project\\train\\weights\\best_v2.pt' # Đường dẫn tương đối hợp lý hơn cho project

class FaceRecognitionApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Hệ thống Nhận diện Khuôn mặt ArcFace - Real-time")
        
        # Load Models (Đường dẫn tương đối hợp lý hơn cho project)
        self.yolo_model = YOLO(model_path)
        self.arcface = ArcFaceHelper()
        self.db_path = 'data/database.pkl'
        self.load_database()

        self.running = False
        self.current_frame = None
        self.aligned_face = None
        
        # --- CÁC BIẾN REAL-TIME MỚI ---
        self.frame_count = 0 
        self.recognition_frequency = 30 # Nhận diện sau mỗi 30 khung hình (~1 giây)
        self.current_recognized_face = None # Lưu kết quả nhận diện hiện tại
        # ------------------------------

        # --- GIAO DIỆN ---
        main_frame = tk.Frame(window)
        main_frame.pack(padx=10, pady=10)

        self.canvas_orig = tk.Canvas(main_frame, width=400, height=300, bg="black")
        self.canvas_orig.grid(row=0, column=0, padx=5)
        
        self.canvas_ai = tk.Canvas(main_frame, width=400, height=300, bg="black")
        self.canvas_ai.grid(row=0, column=1, padx=5)

        # Ô nhập tên khi chụp
        self.name_label = tk.Label(window, text="Tên người nhận diện:", font=("Arial", 10))
        self.name_label.pack()
        self.name_entry = tk.Entry(window, width=30)
        self.name_entry.pack(pady=5)

        # Nút bấm
        btn_frame = tk.Frame(window)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Bắt đầu", bg="green", fg="white", command=self.start).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Dừng", bg="orange", command=self.stop).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="CHỤP & LƯU DB", bg="blue", fg="white", command=self.register_face).pack(side=tk.LEFT, padx=5)
        # Nút XÁC NHẬN (TEST) được xóa bỏ vì hệ thống chạy real-time

    def load_database(self):
        self.database = {} 
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'rb') as f:
                    self.database = pickle.load(f)
                # Kiểm tra xem dữ liệu cũ có phải dạng List chưa
                for name in self.database:
                    if not isinstance(self.database[name], list):
                        self.database[name] = [self.database[name]]
            except:
                self.database = {}

    def save_database(self):
        with open(self.db_path, 'wb') as f:
            pickle.dump(self.database, f)

    def start(self):
        if not self.running:
            self.vid = cv2.VideoCapture(0)
            self.running = True
            threading.Thread(target=self.video_loop, daemon=True).start()

    def stop(self):
        self.running = False
        if hasattr(self, 'vid'): self.vid.release()

    # --- HÀM VIDEO_LOOP ĐƯỢC NÂNG CẤP ---
    def video_loop(self):
        while self.running:
            ret, frame = self.vid.read()
            if not ret: 
                print("Lỗi: Không thể đọc dữ liệu từ webcam.")
                break
            
            self.current_frame = frame.copy()
            
            # Chạy YOLO để detect & pose khuôn mặt
            results = self.yolo_model.predict(frame, conf=0.5, verbose=False)
            
            # 1. Vẽ bounding box và keypoints cơ bản của YOLO
            frame_ai = results[0].plot()
            
            # 2. Xử lý nhận diện real-time sau mỗi 30 khung hình
            self.frame_count += 1
            if self.frame_count >= self.recognition_frequency:
                self.frame_count = 0 # Reset đếm khung hình
                
                # Kiểm tra xem có khuôn mặt nào được phát hiện không
                if len(results[0]) > 0 and results[0].keypoints is not None:
                    keypoints_data = results[0].keypoints.xy[0] 

                    # Đảm bảo đủ điểm mắt để align
                    if keypoints_data.shape[0] >= 2:
                        pts = keypoints_data.cpu().numpy()
                        # Căn chỉnh khuôn mặt
                        self.aligned_face = align_face(frame, pts[0], pts[1])
                        
                        # --- TRÍCH XUẤT VÀ SO SÁNH VECTOR ---
                        test_emb = self.arcface.get_embedding(self.aligned_face)
                        if test_emb is not None:
                            best_name = "Unknown"
                            max_sim_global = -1

                            # Tìm kiếm trong cơ sở dữ liệu (sử dụng danh sách vector)
                            for name, emb_list in self.database.items():
                                for db_emb in emb_list:
                                    sim = self.arcface.compute_similarity(test_emb, db_emb)
                                    if sim > max_sim_global:
                                        max_sim_global = sim
                                        best_name = name

                            # Ngưỡng (threshold) thường là 0.45
                            if max_sim_global > 0.45:
                                # Lưu kết quả nhận diện (bao gồm tọa độ box và tên)
                                # Lấy tọa độ box để vẽ text sau này
                                box = results[0].boxes.xyxy[0].cpu().numpy()
                                self.current_recognized_face = (best_name, max_sim_global, box)
                            else:
                                self.current_recognized_face = None # Không nhận diện được ai đủ khớp
                        else:
                            self.current_recognized_face = None # ArcFace lỗi
                    else:
                        self.current_recognized_face = None # Không đủ điểm mắt
                        self.aligned_face = None
                else:
                    self.current_recognized_face = None # Không có khuôn mặt nào
                    self.aligned_face = None
            
            # 3. Vẽ tên lên màn hình AI nếu có kết quả nhận diện
            if self.current_recognized_face is not None:
                name, sim, box = self.current_recognized_face
                x, y, x2, y2 = box.astype(int)
                text = f"{name} ({sim:.2f})"
                
                # THAY THẾ cv2.putText BẰNG HÀM MỚI:
                frame_ai = draw_vietnamese_text(
                    frame_ai, 
                    text, 
                    (x, y - 30), # Vị trí chữ
                    font_path="C:/Windows/Fonts/arial.ttf", # Đường dẫn font trên Windows
                    font_size=25, 
                    color=(0, 255, 0)
                )
            # Cập nhật hình ảnh lên 2 màn hình Canvas
            try:
                self.show_image(frame, self.canvas_orig)
                self.show_image(frame_ai, self.canvas_ai)
            except Exception as e:
                print(f"Lỗi hiển thị: {e}")
                break
    # ------------------------------------

    def show_image(self, frame, canvas):
        frame = cv2.resize(frame, (400, 300))
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(img))
        canvas.create_image(0, 0, anchor=tk.NW, image=img)
        canvas.image = img

    def register_face(self):
        name = self.name_entry.get().strip()
        if not name or self.aligned_face is None:
            messagebox.showwarning("Lỗi", "Vui lòng nhập tên và đứng trước camera!")
            return
        
        # Sử dụng bản sao để tránh thread làm thay đổi dữ liệu
        face_to_save = self.aligned_face.copy()
        
        emb = self.arcface.get_embedding(face_to_save)
        if emb is not None:
            if name not in self.database:
                self.database[name] = []
            
            # Giới hạn khoảng 10 ảnh
            if len(self.database[name]) >= 10:
                self.database[name].pop(0) 
            
            self.database[name].append(emb)
            self.save_database()
            
            # Lưu ảnh vật lý với số thứ tự
            count = len(self.database[name])
            img_name = f"data/aligned_faces/{name}_{count}.jpg"
            cv2.imwrite(img_name, face_to_save)
            
            messagebox.showinfo("Thành công", f"Đã thêm mẫu thứ {count} cho: {name}")
        else:
            messagebox.showerror("Lỗi", "ArcFace không trích xuất được đặc trưng!")

    # Hàm verify_face (nút Xác nhận) được xóa bỏ vì hệ thống chạy real-time

# Main
if __name__ == "__main__":
    root = tk.Tk()
    if not os.path.exists('data/aligned_faces'): os.makedirs('data/aligned_faces')
    app = FaceRecognitionApp(root)
    root.mainloop()