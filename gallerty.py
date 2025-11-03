import cv2
import os
import sys
import tkinter as tk
from tkinter import ttk
from tkinter import filedialog
from PIL import Image, ImageTk
import datetime

# ==============================
# YOLO MODEL LOADING
# ==============================
weights_path = "yolov3-tiny.weights"
cfg_path = "yolov3-tiny.cfg"
names_path = "coco.names"

if not (os.path.exists(weights_path) and os.path.exists(cfg_path) and os.path.exists(names_path)):
    print("❌ Missing YOLO files. Make sure these exist in the current folder:")
    print(f" - {weights_path}")
    print(f" - {cfg_path}")
    print(f" - {names_path}")
    print("Tip: run 'python download_yolo_files.py' to download them automatically.")
    sys.exit(1)

try:
    net = cv2.dnn.readNet(weights_path, cfg_path)
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    with open(names_path, "r") as f:
        classes = [line.strip() for line in f.readlines()]
except Exception as e:
    print(f"❌ Failed to load YOLO model: {e}")
    print("Please verify the files are valid. You can re-download with 'python download_yolo_files.py'.")
    sys.exit(1)

# ==============================
# SNAPSHOT STORAGE
# ==============================
if not os.path.exists("snapshots"):
    os.makedirs("snapshots")

# ==============================
# MAIN GUI APP
# ==============================
class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-Time Object Detection with Gallery")
        self.root.geometry("1000x700")

        self.cap = cv2.VideoCapture(0)
        self.panel = tk.Label(root)
        self.panel.pack(padx=10, pady=10)

        btn_frame = tk.Frame(root)
        btn_frame.pack()

        self.start_btn = ttk.Button(btn_frame, text="Start Detection", command=self.start_detection)
        self.start_btn.grid(row=0, column=0, padx=10)

        self.stop_btn = ttk.Button(btn_frame, text="Stop Detection", command=self.stop_detection)
        self.stop_btn.grid(row=0, column=1, padx=10)

        self.snapshot_btn = ttk.Button(btn_frame, text="Take Snapshot", command=self.take_snapshot)
        self.snapshot_btn.grid(row=0, column=2, padx=10)

        self.gallery_btn = ttk.Button(btn_frame, text="Open Gallery", command=self.open_gallery)
        self.gallery_btn.grid(row=0, column=3, padx=10)

        self.running = False

    def detect_objects(self, frame):
        height, width, _ = frame.shape
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        class_ids, confidences, boxes = [], [], []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = int(scores.argmax())
                confidence = scores[class_id]
                if confidence > 0.5:
                    center_x, center_y, w, h = (
                        int(detection[0] * width),
                        int(detection[1] * height),
                        int(detection[2] * width),
                        int(detection[3] * height),
                    )
                    x, y = int(center_x - w / 2), int(center_y - h / 2)
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = confidences[i]
            color = (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {int(confidence*100)}%", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def start_detection(self):
        self.running = True
        self.update_frame()

    def stop_detection(self):
        self.running = False

    def update_frame(self):
        if self.running:
            ret, frame = self.cap.read()
            if ret:
                frame = self.detect_objects(frame)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.panel.imgtk = img
                self.panel.config(image=img)
            self.root.after(10, self.update_frame)

    def take_snapshot(self):
        ret, frame = self.cap.read()
        if ret:
            frame = self.detect_objects(frame)
            filename = f"snapshots/snapshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            print(f"[INFO] Snapshot saved: {filename}")

    def open_gallery(self):
        gallery_win = tk.Toplevel(self.root)
        gallery_win.title("Gallery")
        gallery_win.geometry("800x600")

        canvas = tk.Canvas(gallery_win)
        scrollbar = tk.Scrollbar(gallery_win, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        row, col = 0, 0
        for file in os.listdir("snapshots"):
            if file.endswith(".jpg"):
                path = os.path.join("snapshots", file)
                img = Image.open(path).resize((200, 150))
                img_tk = ImageTk.PhotoImage(img)

                lbl = tk.Label(scroll_frame, image=img_tk)
                lbl.image = img_tk
                lbl.grid(row=row, column=col, padx=10, pady=10)

                lbl.bind("<Button-1>", lambda e, p=path: self.open_full_image(p))

                col += 1
                if col == 3:
                    col = 0
                    row += 1

    def open_full_image(self, path):
        img_win = tk.Toplevel(self.root)
        img_win.title("Snapshot Viewer")
        img = Image.open(path)
        img_tk = ImageTk.PhotoImage(img)
        lbl = tk.Label(img_win, image=img_tk)
        lbl.image = img_tk
        lbl.pack()

# ==============================
# RUN APP
# ==============================
if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.mainloop()
