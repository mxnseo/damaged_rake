import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from ultralytics import YOLO
import pyttsx3
import threading
import time

class RakeDetectionApp:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        
        print("모듈 로딩 중...")
        self.model = YOLO('runs/detect/train/weights/best.pt') 
        self.video_path = 'data.mp4' 
        self.cap = cv2.VideoCapture(self.video_path)

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.default_delay = int(1000 / self.fps) 
        self.current_delay = self.default_delay
        
        self.last_tts_time = 0
        self.tts_cooldown = 5.0 
        
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.canvas = tk.Canvas(window, width=width, height=height)
        self.canvas.pack(pady=10)
        
        control_frame = tk.Frame(window)
        control_frame.pack(fill=tk.X, padx=20, pady=10)
        
        self.playing = True
        self.btn_play = tk.Button(control_frame, text="⏸ 일시정지", width=10, command=self.toggle_play)
        self.btn_play.pack(side=tk.LEFT, padx=10)
        
        self.slider_var = tk.DoubleVar()
        self.slider = tk.Scale(
            control_frame, variable=self.slider_var, from_=0, to=self.total_frames, 
            orient=tk.HORIZONTAL, showvalue=False, command=self.seek_video
        )
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        
        tk.Label(control_frame, text="재생 속도:").pack(side=tk.LEFT)
        self.speed_var = tk.StringVar(value="1.0x")
        self.speed_combo = ttk.Combobox(control_frame, textvariable=self.speed_var, values=["0.5x", "1.0x", "1.5x", "2.0x"], width=5, state="readonly")
        self.speed_combo.pack(side=tk.LEFT, padx=10)
        self.speed_combo.bind("<<ComboboxSelected>>", self.change_speed)
        
        self.update_video()
        self.window.mainloop()

    def toggle_play(self):
        self.playing = not self.playing
        self.btn_play.config(text="⏸ 일시정지" if self.playing else "▶ 재생")

    def seek_video(self, value):
        frame_idx = float(value)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        if not self.playing:
            ret, frame = self.cap.read()
            if ret:
                self.process_and_display(frame)

    def change_speed(self, event):
        speed_text = self.speed_var.get()
        speed_multiplier = float(speed_text.replace("x", ""))
        self.current_delay = int(self.default_delay / speed_multiplier)

    def speak_detection(self, count):
        def run_tts():
            engine = pyttsx3.init()
            engine.say(f"{count}개의 레이크 고장이 검출되었습니다.")
            engine.runAndWait()
            
        threading.Thread(target=run_tts, daemon=True).start()

    def process_and_display(self, frame):
        results = self.model(frame, verbose=False, device=0)
        annotated_frame = results[0].plot()
        detect_count = len(results[0].boxes)
        
        if detect_count > 0:
            current_time = time.time()
            if current_time - self.last_tts_time > self.tts_cooldown:
                self.last_tts_time = current_time
                self.speak_detection(detect_count)

        cv2_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(cv2_image)
        self.photo = ImageTk.PhotoImage(image=pil_image)
        
        self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

    def update_video(self):
        if self.playing:
            ret, frame = self.cap.read()
            if ret:
                current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                self.slider_var.set(current_frame)
                self.process_and_display(frame)
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.window.after(self.current_delay, self.update_video)

if __name__ == '__main__':
    root = tk.Tk()
    app = RakeDetectionApp(root, "실시간 레이크 고장 검출 모니터링")