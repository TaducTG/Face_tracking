import tkinter as tk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading

class FacePoseApp:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        
        # --- CẤU HÌNH ĐƯỜNG DẪN MODEL ---
        # Thay đổi đường dẫn này trỏ đến file best.pt của bạn
        self.model_path = 'YOLOv8_Face_Project/train/weights/best.pt'
        try:
            self.model = YOLO(self.model_path)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không tìm thấy model tại: {self.model_path}\nLỗi: {e}")
            self.window.destroy()

        self.video_source = 0 # Webcam máy tính
        self.vid = None
        self.running = False

        # --- GIAO DIỆN (UI) ---
        # Khung chứa 2 màn hình
        self.canvas_frame = tk.Frame(window)
        self.canvas_frame.pack(padx=10, pady=10)

        # Màn hình 1: Camera Gốc
        self.label_orig = tk.Label(self.canvas_frame, text="CAMERA GỐC")
        self.label_orig.grid(row=0, column=0, padx=5)
        self.canvas_orig = tk.Canvas(self.canvas_frame, width=480, height=360, bg="black")
        self.canvas_orig.grid(row=1, column=0, padx=5)

        # Màn hình 2: Nhận diện YOLO
        self.label_ai = tk.Label(self.canvas_frame, text="NHẬN DIỆN (YOLOv8-POSE)")
        self.label_ai.grid(row=0, column=1, padx=5)
        self.canvas_ai = tk.Canvas(self.canvas_frame, width=480, height=360, bg="black")
        self.canvas_ai.grid(row=1, column=1, padx=5)

        # Khung chứa nút bấm
        self.btn_frame = tk.Frame(window)
        self.btn_frame.pack(pady=20)

        self.btn_start = tk.Button(self.btn_frame, text="BẮT ĐẦU", width=20, bg="#2ecc71", fg="white", font=("Arial", 12, "bold"), command=self.start)
        self.btn_start.pack(side=tk.LEFT, padx=10)

        self.btn_stop = tk.Button(self.btn_frame, text="DỪNG", width=20, bg="#e74c3c", fg="white", font=("Arial", 12, "bold"), command=self.stop)
        self.btn_stop.pack(side=tk.LEFT, padx=10)

        # Đóng ứng dụng khi tắt cửa sổ
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

    def start(self):
        if not self.running:
            self.vid = cv2.VideoCapture(self.video_source)
            if not self.vid.isOpened():
                messagebox.showerror("Lỗi", "Không thể mở Webcam!")
                return
            self.running = True
            # Chạy luồng xử lý video riêng để không treo UI
            self.thread = threading.Thread(target=self.process_video, daemon=True)
            self.thread.start()

    def stop(self):
        self.running = False
        if self.vid:
            self.vid.release()
        self.canvas_orig.delete("all")
        self.canvas_ai.delete("all")

    def process_video(self):
        while self.running:
            ret, frame = self.vid.read()
            if ret:
                frame = cv2.resize(frame, (480, 360))
                
                # 1. Xử lý màn hình gốc (Chuyển sang định dạng Tkinter)
                frame_orig = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_orig = Image.fromarray(frame_orig)
                imgtk_orig = ImageTk.PhotoImage(image=img_orig)

                # 2. Xử lý qua YOLOv8-Pose
                # results[0].plot() sẽ tự vẽ box và keypoints lên frame
                results = self.model.predict(frame, conf=0.5, verbose=False)
                frame_ai = results[0].plot() 
                
                frame_ai = cv2.cvtColor(frame_ai, cv2.COLOR_BGR2RGB)
                img_ai = Image.fromarray(frame_ai)
                imgtk_ai = ImageTk.PhotoImage(image=img_ai)

                # Cập nhật lên giao diện
                self.canvas_orig.create_image(0, 0, anchor=tk.NW, image=imgtk_orig)
                self.canvas_orig.image = imgtk_orig
                
                self.canvas_ai.create_image(0, 0, anchor=tk.NW, image=imgtk_ai)
                self.canvas_ai.image = imgtk_ai

    def on_closing(self):
        self.stop()
        self.window.destroy()

# Chạy ứng dụng
root = tk.Tk()
app = FacePoseApp(root, "Phần mềm Nhận diện Khuôn mặt YOLOv8-Pose")
root.mainloop()