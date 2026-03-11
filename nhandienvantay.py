import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from sklearn.tree import DecisionTreeClassifier
import cv2
import os

TRAINING_DATA_DIR = "training_data"

def load_training_data():
    X = []
    y = []
    label_map = {'nuoc': 0, 'nui': 1, 'dai_bang': 2}

    for label, index in label_map.items():
        folder_path = os.path.join(TRAINING_DATA_DIR, label)
        if not os.path.exists(folder_path):
            print(f"Thư mục {folder_path} không tồn tại.")
            continue
        
        for filename in os.listdir(folder_path):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"Không thể đọc ảnh {img_path} hãy kiểm tra định dạng và quyền truy cập.")
                continue
            img_resized = cv2.resize(img, (64, 64))
            X.append(img_resized.flatten())
            y.append(index)

    if not X or not y:
        print("Không có dữ liệu để huấn luyện.")
    return np.array(X), np.array(y)

X, y = load_training_data()
print(f"Kích thước X: {X.shape}, Kích thước y: {y.shape}")
clf = DecisionTreeClassifier()
clf.fit(X, y)

def identify_fingerprint(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        return "Không thể đọc ảnh hãy kiểm tra định dạng và quyền truy cập."

    img_resized = cv2.resize(img, (64, 64))
    features = img_resized.flatten().reshape(1, -1)
    result = clf.predict(features)[0]

    descriptions = {
        0: "Vân tay hệ nước: đường thẳng, song song.",
        1: "Vân tay hệ núi: đường nét uốn lượn, vòng tròn.",
        2: "Vân tay hệ đại bàng: hình tam giác hoặc chữ V."
    }

    return descriptions[result]

def load_image():
    filepath = filedialog.askopenfilename(filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp")])
    if filepath:
        img = Image.open(filepath)
        img.thumbnail((250, 250))
        img = ImageTk.PhotoImage(img)
        
        image_label.config(image=img)
        image_label.image = img

        result = identify_fingerprint(filepath)
        result_label.config(text=f"Kết quả: {result}")

root = tk.Tk()
root.title("Nhận diện vân tay")
root.geometry("600x600")
root.configure(bg="#1e1e1e")

# Title label
title_label = tk.Label(root, text="Nhận diện vân tay", font=("Arial", 20, "bold"), bg="#1e1e1e", fg="#00BFFF")
title_label.pack(pady=20)

# Button styling
file_button = tk.Button(root, text="Chọn vân tay", command=load_image, width=20, height=2, bg="#00BFFF", fg="white", font=("Arial", 12))
file_button.pack(pady=10)

# Image display frame
image_frame = tk.Frame(root, bg="#2e2e2e", bd=2, relief="groove")
image_frame.pack(pady=10)

image_label = tk.Label(image_frame, bg="#2e2e2e")
image_label.pack(pady=10)

# Result label
result_label = tk.Label(root, text="Kết quả:  ", font=("Arial", 12), bg="#1e1e1e", fg="white")
result_label.pack(pady=10)

root.mainloop()
