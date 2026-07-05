import cv2
import PIL.Image, PIL.ImageTk
import customtkinter as ctk
import numpy as np
from collections import deque, Counter
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tkinter import filedialog
import threading
import time

# --- KONFIGURASI TEMA ---
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class TrashNetMasterApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("TrashNet AI Master Dashboard - O, R, UR Detection")
        self.geometry("1200x800")

        # 1. LOAD MODEL (3 Kelas)
        try:
            self.model = load_model('model_O_R_UR_best.h5') 
            self.labels = ['Organic (O)', 'Recyclable (R)', 'Unrecyclable (UR)']
            self.colors = {
                'Organic (O)': '#27AE60',        # Hijau
                'Recyclable (R)': '#2980B9',     # Biru
                'Unrecyclable (UR)': '#E74C3C'   # Merah
            }
        except Exception as e:
            print(f"Error loading model: {e}")
            exit()

        # 2. STATE & STABILITY BUFFER
        self.is_running = True              
        self.current_mode = "camera"
        self.camera_index = 0
        self.cap = cv2.VideoCapture(self.camera_index)
        self.camera_lock = threading.Lock() 
        
        # Threading States
        self.latest_frame = None
        self.is_processing = False  
        self.pred_idx = -1 
        self.pred_conf = 0.0
        
        # FITUR BARU: Counter untuk mencegah layar kedap-kedip
        self.empty_frame_counter = 0 
        
        # Buffer untuk menstabilkan prediksi (Voting)
        self.prediction_buffer = deque(maxlen=45) 

        # 3. UI LAYOUT
        self.setup_ui()

        # 4. START THREADS
        threading.Thread(target=self.video_stream_worker, daemon=True).start()
        self.update_gui_loop()

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- SEKSI KIRI: DISPLAY ---
        self.display_frame = ctk.CTkFrame(self, corner_radius=20)
        self.display_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        self.display_label = ctk.CTkLabel(self.display_frame, text="")
        self.display_label.pack(expand=True, fill="both", padx=15, pady=15)

        # --- SEKSI KANAN: DASHBOARD ---
        self.side_panel = ctk.CTkFrame(self, corner_radius=20, width=320)
        self.side_panel.grid(row=0, column=1, padx=(0, 20), pady=20, sticky="nsew")

        ctk.CTkLabel(self.side_panel, text="TRASH AI", font=("Poppins", 32, "bold")).pack(pady=(40, 5))
        self.lbl_mode = ctk.CTkLabel(self.side_panel, text="MODE: LIVE CAMERA", text_color="#2ECC71")
        self.lbl_mode.pack()

        # Kartu Hasil Utama
        self.info_card = ctk.CTkFrame(self.side_panel, corner_radius=15, fg_color="#1A1A1A")
        self.info_card.pack(padx=20, pady=20, fill="x")
        self.lbl_main_res = ctk.CTkLabel(self.info_card, text="Scanning...", font=("Roboto", 28, "bold"), text_color="#7F8C8D")
        self.lbl_main_res.pack(pady=25)

        # Progress Bar Confidence
        self.bar_conf = ctk.CTkProgressBar(self.side_panel, width=240)
        self.bar_conf.set(0)
        self.bar_conf.pack(pady=(10, 5))
        self.lbl_conf_num = ctk.CTkLabel(self.side_panel, text="Confidence: 0.0%", font=("Roboto", 13))
        self.lbl_conf_num.pack()

        # --- FITUR PILIHAN KAMERA ---
        ctk.CTkLabel(self.side_panel, text="PILIH SOURCE KAMERA:", font=("Roboto", 12, "bold")).pack(pady=(15, 5))
        self.camera_select = ctk.CTkOptionMenu(
            self.side_panel, 
            values=["Kamera 0 (Internal/Webcam)", "Kamera 1 (External)"],
            command=self.switch_camera,
            fg_color="#34495E",
            button_color="#2C3E50"
        )
        self.camera_select.set("Kamera 0 (Internal/Webcam)" if self.camera_index == 0 else "Kamera 1 (External)")
        self.camera_select.pack(padx=30, fill="x", pady=(0, 20))

        # Tombol Navigasi
        ctk.CTkButton(self.side_panel, text="📁 UPLOAD IMAGE", command=self.upload_image, fg_color="#27AE60", height=40).pack(pady=10, padx=30, fill="x")
        ctk.CTkButton(self.side_panel, text="📷 LIVE CAMERA", command=self.switch_to_camera, fg_color="#3498DB", height=40).pack(pady=10, padx=30, fill="x")
        ctk.CTkButton(self.side_panel, text="🔄 RESET SCANNING", command=self.reset_scanning, fg_color="#E67E22", height=40).pack(pady=10, padx=30, fill="x")
        ctk.CTkButton(self.side_panel, text="CLOSE APP", command=self.close_app, fg_color="#C0392B", height=40).pack(side="bottom", pady=40, padx=30, fill="x")

    def adjust_gamma(self, image, gamma=1.0):
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    def auto_enhance_light(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        
        target_brightness = 120 
        ratio = target_brightness / (brightness + 1e-6)
        if ratio > 1.4: ratio = 1.4
        if ratio < 0.8: ratio = 0.8
        
        enhanced = cv2.convertScaleAbs(frame, alpha=ratio, beta=5)
        if brightness < 70:
            enhanced = self.adjust_gamma(enhanced, gamma=1.4)
        return enhanced

    def video_stream_worker(self):
        while hasattr(self, 'is_running') and self.is_running:
            if self.current_mode == "camera":
                with self.camera_lock:
                    if self.cap.isOpened():
                        ret, frame = self.cap.read()
                    else:
                        ret = False
                        
                if ret:
                    self.latest_frame = frame
                    if not self.is_processing:
                        self.is_processing = True
                        threading.Thread(target=self.heavy_ai_inference, args=(frame.copy(),), daemon=True).start()
            time.sleep(0.02) 

    def switch_camera(self, choice):
        new_index = 0 if "Kamera 0" in choice else 1
        if new_index == self.camera_index: return 
        self.camera_index = new_index
        def reinit_camera():
            with self.camera_lock:
                if self.cap.isOpened():
                    self.cap.release()
                self.cap = cv2.VideoCapture(self.camera_index)
            self.switch_to_camera()
        threading.Thread(target=reinit_camera, daemon=True).start()

    def heavy_ai_inference(self, frame):
        try:
            frame = self.auto_enhance_light(frame)
            frame_filtered = cv2.GaussianBlur(frame, (3, 3), 0)

            lab = cv2.cvtColor(frame_filtered, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            frame_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

            h, w = frame_enhanced.shape[:2]
            # KOTAK FOKUS DIPERBESAR: 70% dari ukuran layar
            side = int(min(h, w) * 0.7) 
            start_x, start_y = (w - side) // 2, (h - side) // 2
            img_crop = frame_enhanced[start_y:start_y+side, start_x:start_x+side].copy()
            
            gray_crop = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray_crop, 30, 100) 
            edge_density = np.count_nonzero(edges) / (side * side)

            print(f"[DEBUG] Edge Density: {edge_density:.4f}") 

            # THRESHOLD DITURUNKAN: Menjadi 0.0015 karena kotak melebar
            if edge_density < 0.0015: 
                self.pred_idx = -1  
                self.pred_conf = 0.0
                return 

            input_img = cv2.resize(img_crop, (224, 224))
            input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
            
            kernel_sharp = np.array([[0, -0.5, 0], 
                                     [-0.5, 3, -0.5], 
                                     [0, -0.5, 0]]) / 1.0
            input_img_sharp = cv2.filter2D(input_img, -1, kernel_sharp)
            input_img_final = cv2.addWeighted(input_img, 0.8, input_img_sharp, 0.2, 0)

            img_array = preprocess_input(np.array(input_img_final, dtype=np.float32))
            img_array = np.expand_dims(img_array, axis=0)

            preds = self.model.predict(img_array, verbose=0)[0]
            self.pred_idx = np.argmax(preds)
            self.pred_conf = preds[self.pred_idx]
            
        except Exception as e:
            print(f"Error pada inferensi AI: {e}")
        finally:
            self.is_processing = False 

    def update_gui_loop(self):
        if not hasattr(self, 'is_running') or not self.is_running: return

        if self.current_mode == "camera" and self.latest_frame is not None:
            frame_disp = self.latest_frame.copy()
            
            # ==========================================================
            # LOGIKA ANTI-KEDIP (ANTI-FLICKER)
            # ==========================================================
            if self.pred_idx == -1 or self.pred_conf < 0.60:
                self.empty_frame_counter += 1
                
                # Jangan langsung reset! Tunggu sampai 15 frame kosong beruntun
                if self.empty_frame_counter > 15:
                    if len(self.prediction_buffer) > 0:
                        self.prediction_buffer.clear()
                    
                    self.lbl_main_res.configure(text="Scanning...", text_color="#7F8C8D")
                    self.bar_conf.set(0)
                    self.lbl_conf_num.configure(text="Confidence: 0.0%")
            else:
                # Jika ada objek, langsung reset timer kosong menjadi 0
                self.empty_frame_counter = 0 
                self.prediction_buffer.append(self.pred_idx)
                
                if len(self.prediction_buffer) >= 15: 
                    data = Counter(self.prediction_buffer)
                    final_idx, count = data.most_common(1)[0]
                    
                    if count >= (len(self.prediction_buffer) * 0.60):
                        label = self.labels[final_idx]
                        self.lbl_main_res.configure(text=label, text_color=self.colors[label])
                    else:
                        self.lbl_main_res.configure(text="Analyzing...", text_color="#F1C40F")
                else:
                    self.lbl_main_res.configure(text="Scanning...", text_color="#7F8C8D")
                    
                self.bar_conf.set(self.pred_conf)
                self.lbl_conf_num.configure(text=f"Confidence: {self.pred_conf*100:.1f}%")

            # OVERLAY KOTAK PENUNJUK FOKUS
            h, w = frame_disp.shape[:2]
            box_size = int(min(h, w) * 0.7) # Visual Kotak 70%
            
            x1 = w // 2 - box_size // 2
            y1 = h // 2 - box_size // 2
            x2 = w // 2 + box_size // 2
            y2 = h // 2 + box_size // 2
            
            cv2.rectangle(frame_disp, (x1, y1), (x2, y2), (120, 120, 120), 1, cv2.LINE_AA)
            
            corner_line_len = 35  
            thickness = 4          
            color = (113, 204, 46) 
            
            cv2.line(frame_disp, (x1, y1), (x1 + corner_line_len, y1), color, thickness, cv2.LINE_AA)
            cv2.line(frame_disp, (x1, y1), (x1, y1 + corner_line_len), color, thickness, cv2.LINE_AA)
            cv2.line(frame_disp, (x2, y1), (x2 - corner_line_len, y1), color, thickness, cv2.LINE_AA)
            cv2.line(frame_disp, (x2, y1), (x2, y1 + corner_line_len), color, thickness, cv2.LINE_AA)
            cv2.line(frame_disp, (x1, y2), (x1 + corner_line_len, y2), color, thickness, cv2.LINE_AA)
            cv2.line(frame_disp, (x1, y2), (x1, y2 - corner_line_len), color, thickness, cv2.LINE_AA)
            cv2.line(frame_disp, (x2, y2), (x2 - corner_line_len, y2), color, thickness, cv2.LINE_AA)
            cv2.line(frame_disp, (x2, y2), (x2, y2 - corner_line_len), color, thickness, cv2.LINE_AA)

            cv2.putText(frame_disp, "PLACE OBJECT HERE", (x1 + 10, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            
            frame_rgb = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB)
            img_pil = PIL.Image.fromarray(frame_rgb).resize((720, 540))
            img_tk = PIL.ImageTk.PhotoImage(image=img_pil)
            self.display_label.configure(image=img_tk)
            self.display_label.image = img_tk

        self.after(10, self.update_gui_loop)

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if file_path:
            self.current_mode = "image"
            self.lbl_mode.configure(text="MODE: STATIC IMAGE", text_color="#E67E22")
            img = cv2.imread(file_path)
            if img is not None:
                self.is_processing = True
                self.heavy_ai_inference(img)
                
                if self.pred_idx == -1:
                    self.lbl_main_res.configure(text="No Object Detected", text_color="#7F8C8D")
                else:
                    label = self.labels[self.pred_idx]
                    self.lbl_main_res.configure(text=label, text_color=self.colors[label])
                    
                self.bar_conf.set(self.pred_conf)
                self.lbl_conf_num.configure(text=f"Confidence: {self.pred_conf*100:.1f}%")
                
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_pil = PIL.Image.fromarray(img_rgb).resize((720, 540))
                img_tk = PIL.ImageTk.PhotoImage(image=img_pil)
                self.display_label.configure(image=img_tk)
                self.display_label.image = img_tk

    def switch_to_camera(self):
        self.current_mode = "camera"
        self.lbl_mode.configure(text="MODE: LIVE CAMERA", text_color="#2ECC71")
        self.prediction_buffer.clear()

    def reset_scanning(self):
        self.prediction_buffer.clear()
        self.pred_idx = -1
        self.pred_conf = 0.0
        self.empty_frame_counter = 0
        self.lbl_main_res.configure(text="Scanning...", text_color="#7F8C8D")
        self.bar_conf.set(0)
        self.lbl_conf_num.configure(text="Confidence: 0.0%")
        if self.current_mode == "image":
            self.switch_to_camera()

    def close_app(self):
        self.is_running = False
        with self.camera_lock:
            if hasattr(self, 'cap') and self.cap.isOpened():
                self.cap.release()
        self.destroy()

if __name__ == "__main__":
    app = TrashNetMasterApp()
    app.protocol("WM_DELETE_WINDOW", app.close_app)
    app.mainloop()