# Sử dụng Python phiên bản nhẹ (slim) để giảm dung lượng image
FROM python:3.10-slim

# Thiết lập thư mục làm việc trong container
WORKDIR /app

# Copy file danh sách thư viện vào trước để tối ưu hóa cache của Docker
COPY requirements.txt .

# Cài đặt các thư viện
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ mã nguồn vào thư mục /app
COPY . .

# Mở cổng 8000 (cổng mặc định của FastAPI/Uvicorn)
EXPOSE 8000

# Lệnh khởi chạy API
CMD ["uvicorn", "quiz_generator:app", "--host", "0.0.0.0", "--port", "8000"]