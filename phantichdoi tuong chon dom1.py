import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from scipy.spatial.distance import euclidean

# Đường dẫn đến thư mục chứa dữ liệu huấn luyện
data_directory = r'C:\xulyanh\training_data'

# Danh sách các tệp ảnh và nhãn tương ứng
images = []
labels = []

# Duyệt qua các thư mục con (normal, ulcer)
for label, subdir in enumerate(['normal', 'ulcer']):
    subdir_path = os.path.join(data_directory, subdir)
    
    # Duyệt qua tất cả các tệp ảnh trong thư mục con
    for file_name in os.listdir(subdir_path):
        file_path = os.path.join(subdir_path, file_name)
        
        # Đọc ảnh
        image = cv2.imread(file_path)
        
        if image is not None:
            # Chuyển đổi ảnh sang dạng mà mô hình có thể xử lý (ví dụ: chuyển sang grayscale hoặc resize ảnh)
            image_resized = cv2.resize(image, (100, 100))  # Resize ảnh nếu cần
            
            # Thêm ảnh vào danh sách và gán nhãn
            images.append(image_resized)
            labels.append(label)

# Chuyển danh sách ảnh và nhãn thành numpy arrays
X = np.array(images)
y = np.array(labels)

# Chia dữ liệu thành tập huấn luyện và kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Chuyển ảnh từ 3D (H, W, C) sang 2D (H*W*C, )
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

# Lưu các đặc trưng ảnh huấn luyện để so sánh với ảnh mới
X_train_flat_features = X_train_flat.tolist()

# Khởi tạo và huấn luyện mô hình cây quyết định
clf = DecisionTreeClassifier()
clf.fit(X_train_flat, y_train)

# Đánh giá mô hình
accuracy = clf.score(X_test_flat, y_test)
print(f"Độ chính xác của mô hình: {accuracy * 100:.2f}%")

# Hàm kiểm tra ảnh dạ dày (đơn giản)
def is_known_gastric_image(image):
    # Kiểm tra xem ảnh có kích thước hợp lý không
    if image.shape[0] < 50 or image.shape[1] < 50:
        return False
    
    # Kiểm tra đặc trưng của ảnh mới so với ảnh trong tập huấn luyện
    image_resized = cv2.resize(image, (100, 100))
    image_flat = image_resized.flatten()  # Chuyển ảnh thành mảng 1 chiều
    
    # Tính khoảng cách Euclidean giữa đặc trưng ảnh mới và các ảnh huấn luyện
    distances = [euclidean(image_flat, feature) for feature in X_train_flat_features]
    
    # Nếu khoảng cách quá lớn (ví dụ > 10000), coi như ảnh không xác định
    if min(distances) > 10000:  # Giá trị ngưỡng có thể điều chỉnh
        return False
    
    return True

# Hàm xử lý ảnh để phân loại bằng mô hình đã huấn luyện
def classify_image_with_model(image_path):
    # Đọc ảnh và xử lý giống như trong quá trình huấn luyện
    image = cv2.imread(image_path)
    
    if image is None:
        messagebox.showerror("Lỗi", "Không thể đọc ảnh từ đường dẫn này!")
        return "Không xác định"
    
    # Kiểm tra nếu ảnh không phải là ảnh dạ dày
    if not is_known_gastric_image(image):
        return "Ảnh không hợp lệ"
    
    # Resize ảnh và phân loại
    image_resized = cv2.resize(image, (100, 100))  # Resize ảnh
    image_flat = image_resized.reshape(1, -1)  # Chuyển ảnh thành dạng 1D
    
    # Dự đoán với mô hình đã huấn luyện
    prediction = clf.predict(image_flat)
    
    # Kiểm tra nếu ảnh có thể phân loại được
    if prediction == 0:
        return "Bình thường"
    elif prediction == 1:
        return "Viêm loét"
    else:
        return "Không xác định"

# Hàm lưu kết quả ảnh trích xuất đặc trưng đốm
def save_result_to_image(spots_image):
    # Lưu ảnh với đặc trưng đốm
    file_path = filedialog.asksaveasfilename(defaultextension=".jpg", filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
    
    if file_path:
        try:
            cv2.imwrite(file_path, spots_image)  # Lưu ảnh với OpenCV
            messagebox.showinfo("Thông báo", "Kết quả đã được lưu thành công!")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể lưu ảnh: {e}")

# Hàm trích chọn đặc trưng đốm từ ảnh
def extract_spot_features(image):
    # Chuyển ảnh sang dạng xám (grayscale) để dễ dàng xử lý
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Áp dụng một ngưỡng để phát hiện các khu vực sáng (có thể là đốm)
    _, threshold_image = cv2.threshold(gray_image, 200, 255, cv2.THRESH_BINARY)
    
    # Tìm các vùng có đốm (dựa trên các điểm sáng)
    contours, _ = cv2.findContours(threshold_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Vẽ các đốm (contours) lên ảnh gốc
    spots_image = image.copy()
    cv2.drawContours(spots_image, contours, -1, (0, 255, 0), 3)  # Màu xanh để vẽ đốm
    
    return spots_image, contours

# Lưu ảnh đã chọn để trích xuất đặc trưng đốm
selected_image = None

# Hàm chọn ảnh và phân loại ảnh
def select_and_classify_image():
    global selected_image  # Sử dụng biến toàn cục để lưu ảnh đã chọn
    file_path = filedialog.askopenfilename(title="Chọn ảnh", filetypes=[("Image files", "*.jpg;*.png;*.jpeg")])
    
    if not file_path:
        return
    
    selected_image = cv2.imread(file_path)
    
    if selected_image is None:
        messagebox.showerror("Lỗi", "Không thể đọc ảnh từ đường dẫn này!")
        return
    
    status = classify_image_with_model(file_path)
    
    if status == "Ảnh không hợp lệ":
        messagebox.showwarning("Cảnh báo", "Ảnh không phải là dạ dày hoặc không hợp lệ!")
    elif status == "Không xác định":
        messagebox.showwarning("Cảnh báo", "Ảnh không thể phân loại!")
    
    if status:
        result_label.config(text=f"Trạng thái: {status}")
        
        # Hiển thị ảnh đã phân loại
        image_pil = Image.fromarray(cv2.cvtColor(selected_image, cv2.COLOR_BGR2RGB))
        
        # Đặt kích thước cố định cho ảnh hiển thị (400x400 px)
        target_size = (400, 400)
        image_pil = image_pil.resize(target_size, Image.Resampling.LANCZOS)
        
        # Chuyển đổi Image thành dạng có thể hiển thị trong Tkinter
        image_tk = ImageTk.PhotoImage(image_pil)
        
        # Hiển thị ảnh đã phân loại
        image_label.config(image=image_tk)
        image_label.image = image_tk  # Cần giữ tham chiếu để ảnh không bị mất

# Hàm trích xuất đặc trưng đốm và hiển thị
def extract_and_display_spots():
    if selected_image is None:
        messagebox.showwarning("Cảnh báo", "Vui lòng chọn một ảnh trước!")
        return
    
    spots_image, contours = extract_spot_features(selected_image)
    
    # Hiển thị ảnh với các đặc trưng đốm
    spots_image_pil = Image.fromarray(cv2.cvtColor(spots_image, cv2.COLOR_BGR2RGB))
    target_size = (400, 400)
    spots_image_pil = spots_image_pil.resize(target_size, Image.Resampling.LANCZOS)
    
    spots_image_tk = ImageTk.PhotoImage(spots_image_pil)
    
    image_label.config(image=spots_image_tk)
    image_label.image = spots_image_tk  # Cần giữ tham chiếu để ảnh không bị mất

# Hàm reset giao diện
def reset_interface():
    global selected_image
    # Giữ ảnh đã chọn, nhưng ẩn kết quả phân loại và đặc trưng đốm
    result_label.config(text="Đang chờ xử lý...")
    
    # Đặt lại ảnh hiển thị về ảnh gốc đã chọn, nếu có
    if selected_image is not None:
        image_pil = Image.fromarray(cv2.cvtColor(selected_image, cv2.COLOR_BGR2RGB))
        target_size = (400, 400)
        image_pil = image_pil.resize(target_size, Image.Resampling.LANCZOS)
        
        image_tk = ImageTk.PhotoImage(image_pil)
        image_label.config(image=image_tk)
        image_label.image = image_tk  # Cần giữ tham chiếu để ảnh không bị mất

# Tạo cửa sổ giao diện
root = tk.Tk()
root.title("Ứng Dụng Xử Lý Ảnh Viêm Loét Dạ Dày")
root.geometry("900x700")  # Đặt kích thước cửa sổ

# Thêm màu nền cho cửa sổ
root.config(bg="#f0f0f0")

# Tạo khung cho ảnh (khung ảnh luôn có sẵn khi mở ứng dụng)
image_frame = tk.Frame(root, bg="#f0f0f0")
image_frame.pack(pady=20)

# Tạo nhãn cho ảnh đã chọn
image_label = tk.Label(image_frame, bg="#f0f0f0")
image_label.pack(side=tk.LEFT, padx=10)

# Tạo khung cho các nút và kết quả
button_frame = tk.Frame(root, bg="#f0f0f0")
button_frame.pack(pady=10)

# Căn giữa ba nút và hiển thị chúng
select_button = tk.Button(button_frame, text="Chọn ảnh", command=select_and_classify_image, font=("Arial", 12), bg="#4CAF50", fg="white", relief="raised", bd=2)
save_button = tk.Button(button_frame, text="Lưu kết quả", command=lambda: save_result_to_image(selected_image), font=("Arial", 12), bg="#2196F3", fg="white", relief="raised", bd=2)
spot_button = tk.Button(button_frame, text="Trích chọn đặc trưng đốm", command=extract_and_display_spots, font=("Arial", 12), bg="#FF5722", fg="white", relief="raised", bd=2)
reset_button = tk.Button(button_frame, text="Reset", command=reset_interface, font=("Arial", 12), bg="#9E9E9E", fg="white", relief="raised", bd=2)

# Sử dụng pack để căn giữa
select_button.pack(side=tk.LEFT, padx=10, pady=10)
save_button.pack(side=tk.LEFT, padx=10, pady=10)
spot_button.pack(side=tk.LEFT, padx=10, pady=10)
reset_button.pack(side=tk.LEFT, padx=10, pady=10)

# Tạo khung kết quả
result_frame = tk.Frame(root, bg="#f0f0f0", bd=2, relief="solid")
result_frame.pack(pady=20, fill="x", padx=20)

# Nhãn kết quả
result_label = tk.Label(result_frame, text="Đang chờ xử lý...", font=("Arial", 12), bg="#f0f0f0")
result_label.pack(padx=10, pady=10)

# Chạy giao diện
root.mainloop()
