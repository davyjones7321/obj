import cv2
import os
import time
import threading
import tkinter as tk
from tkinter import messagebox, Toplevel, filedialog
from PIL import Image, ImageTk

class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Detection")
        self.root.geometry("1000x750")
        self.root.configure(bg="#1e1e1e")

        
        self.cfg = "yolov3-tiny.cfg"
        self.weights = "yolov3-tiny.weights"
        self.names_path = "coco.names"

        if not os.path.exists(self.cfg) or not os.path.exists(self.weights):
            messagebox.showerror("Error", "Missing YOLO model files (cfg/weights).")
            return

        
        with open(self.names_path, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]

        self.net = cv2.dnn.readNet(self.weights, self.cfg)
        self.layer_names = self.net.getLayerNames()
        self.output_layers = [self.layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        self.colors = (0, 255, 0)

       
        self.cap = None
        self.running = False
        self.frame = None

        
        self.save_dir = "snapshots"
        os.makedirs(self.save_dir, exist_ok=True)

       
        self.landing_frame = tk.Frame(self.root, bg="#1e1e1e")
        self.landing_frame.pack(fill="both", expand=True)

        heading = tk.Label(self.landing_frame, text="Object Detection", font=("Helvetica", 36, "bold"), fg="white", bg="#1e1e1e")
        heading.pack(pady=50)

        credits = [
            "Created by students at ICEAS",
            "Mohammed Taher",
            "Abdul Khader",
            "Kashif Kamran"
        ]
        for c in credits:
            tk.Label(self.landing_frame, text=c, font=("Arial", 16), fg="lightgray", bg="#1e1e1e").pack(pady=5)

        self.start_app_btn = tk.Button(
            self.landing_frame, text="Start Application", command=self.show_detection_page,
            width=20, height=2, bg="#4caf50", fg="white", font=("Arial", 14, "bold")
        )
        self.start_app_btn.pack(pady=40)

        footer_frame = tk.Frame(self.landing_frame, bg="#1e1e1e")
        footer_frame.pack(side="bottom", anchor="se", padx=20, pady=20)

        tk.Label(
            footer_frame, text="Impact College of Engineering and Applied Sciences",
            font=("Arial", 12), fg="white", bg="#1e1e1e"
        ).pack(anchor="e")

        tk.Label(
            footer_frame,
            text="Kodigehalli, South, 60 Feet Rd, Sahakar Nagar, Koti Hosahalli, Bengaluru, Karnataka 560092",
            font=("Arial", 10), fg="lightgray", bg="#1e1e1e"
        ).pack(anchor="e")

        
        self.detection_frame = tk.Frame(self.root, bg="#1e1e1e")

        self.video_label = tk.Label(self.detection_frame, bg="#1e1e1e")
        self.video_label.pack(pady=10)

        btn_frame = tk.Frame(self.detection_frame, bg="#1e1e1e")
        btn_frame.pack(pady=20)

        self.start_btn = tk.Button(btn_frame, text="Start Detection", command=self.start_detection, width=15, height=2, bg="#4caf50", fg="white")
        self.start_btn.grid(row=0, column=0, padx=10)

        self.stop_btn = tk.Button(btn_frame, text="Stop Detection", command=self.stop_detection, width=15, height=2, bg="#f44336", fg="white")
        self.stop_btn.grid(row=0, column=1, padx=10)

        self.snapshot_btn = tk.Button(btn_frame, text="Take Snapshot", command=self.take_snapshot, width=15, height=2, bg="#2196f3", fg="white")
        self.snapshot_btn.grid(row=0, column=2, padx=10)

        self.gallery_btn = tk.Button(btn_frame, text="Open Gallery", command=self.open_gallery, width=15, height=2, bg="#9c27b0", fg="white")
        self.gallery_btn.grid(row=0, column=3, padx=10)

        self.upload_btn = tk.Button(btn_frame, text="Upload Video", command=self.upload_video_detection, width=15, height=2, bg="#ff9800", fg="white")
        self.upload_btn.grid(row=1, column=0, columnspan=2, padx=10, pady=(10, 0))

        self.status_label = tk.Label(self.detection_frame, text="Status: Idle", fg="white", bg="#1e1e1e", font=("Arial", 12))
        self.status_label.pack(pady=10)

    def show_detection_page(self):
        self.landing_frame.pack_forget()
        self.detection_frame.pack(fill="both", expand=True)

    def start_detection(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot access webcam.")
            return
        self.running = True
        threading.Thread(target=self.update_frame, daemon=True).start()
        self.status_label.config(text="Status: Running")

    def stop_detection(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.status_label.config(text="Status: Stopped")
        if hasattr(self, 'current_video_path'):
            delattr(self, 'current_video_path')

    def take_snapshot(self):
        if self.frame is not None:
            snap_path = os.path.join(self.save_dir, f"snapshot_{int(time.time())}.jpg")
            cv2.imwrite(snap_path, self.frame)
            messagebox.showinfo("Snapshot Saved", f"Saved snapshot to:\n{snap_path}")

    def open_gallery(self):
        gallery = Toplevel(self.root)
        gallery.title("Gallery")
        gallery.geometry("800x600")
        gallery.configure(bg="#1e1e1e")

        refresh_btn = tk.Button(gallery, text="🔄 Refresh", command=lambda: self.load_gallery(gallery), bg="#4caf50", fg="white", font=("Arial", 12, "bold"))
        refresh_btn.pack(pady=10)
        self.load_gallery(gallery)

    def load_gallery(self, window):
        for widget in window.winfo_children():
            if isinstance(widget, tk.Label) and widget != window.children['!button']:
                widget.destroy()

        img_files = [f for f in os.listdir(self.save_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if not img_files:
            tk.Label(window, text="No snapshots found.", fg="white", bg="#1e1e1e", font=("Arial", 14)).pack()
            return

        frame = tk.Frame(window, bg="#1e1e1e")
        frame.pack()

        for i, img_file in enumerate(sorted(img_files, reverse=True)):
            img_path = os.path.join(self.save_dir, img_file)
            img = Image.open(img_path).resize((200, 150))
            imgtk = ImageTk.PhotoImage(img)
            lbl = tk.Label(frame, image=imgtk, bg="#1e1e1e")
            lbl.image = imgtk
            lbl.grid(row=i // 4, column=i % 4, padx=10, pady=10)
            lbl.bind("<Button-1>", lambda e, p=img_path: self.open_full_image(p))

    def open_full_image(self, path):
        top = Toplevel(self.root)
        top.title("Snapshot Viewer")
        img = Image.open(path)
        imgtk = ImageTk.PhotoImage(img)
        lbl = tk.Label(top, image=imgtk)
        lbl.image = imgtk
        lbl.pack()

    def upload_video_detection(self):
        filetypes = (
            ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
            ("All Files", "*.*"),
        )
        filepath = filedialog.askopenfilename(title="Select Video File", filetypes=filetypes)
        if filepath:
            self.start_video_file_detection(filepath)

    def start_video_file_detection(self, filepath):
        self.stop_detection()
        self.cap = cv2.VideoCapture(filepath)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open selected video file.")
            return
        self.current_video_path = filepath
        self.running = True
        self.status_label.config(text="Status: Processing Video File")
        threading.Thread(target=self.process_video_file, daemon=True).start()

    def process_video_file(self):
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        current_frame_index = 0
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            height, width, _ = frame.shape
            blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
            self.net.setInput(blob)
            outs = self.net.forward(self.output_layers)

            class_ids = []
            confidences = []
            boxes = []

            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = int(scores.argmax())
                    confidence = scores[class_id]
                    if confidence > 0.3:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)

            for i in range(len(boxes)):
                if i in indexes:
                    x, y, w, h = boxes[i]
                    label = str(self.classes[class_ids[i]])
                    conf = int(confidences[i] * 100)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), self.colors, 2)
                    cv2.putText(frame, f"{label} ({conf}%)", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors, 2)

            self.frame = frame
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

            current_frame_index += 1
            if total_frames > 0:
                self.status_label.config(text=f"Status: Processing Video (Frame {current_frame_index}/{total_frames})")

        if self.cap:
            self.cap.release()
        self.running = False
        self.status_label.config(text="Status: Video Processing Complete")

    def update_frame(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            height, width, _ = frame.shape
            blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
            self.net.setInput(blob)
            outs = self.net.forward(self.output_layers)

            class_ids = []
            confidences = []
            boxes = []

            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = int(scores.argmax())
                    confidence = scores[class_id]
                    if confidence > 0.3:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)

            for i in range(len(boxes)):
                if i in indexes:
                    x, y, w, h = boxes[i]
                    label = str(self.classes[class_ids[i]])
                    conf = int(confidences[i] * 100)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), self.colors, 2)
                    cv2.putText(frame, f"{label} ({conf}%)", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors, 2)

            self.frame = frame
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        self.cap.release()


def main():
    root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
