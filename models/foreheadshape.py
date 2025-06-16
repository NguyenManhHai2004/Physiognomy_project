import cv2
import mediapipe as mp
import numpy as np

# Khởi tạo các module
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Định nghĩa các điểm landmark cho các vùng
EYE_TOP_LANDMARKS = [159, 386]  # Đỉnh mắt trái và phải (upper eyelid)
EYE_BOTTOM_LANDMARKS = [145, 374]  # Đáy mắt trái và phải (lower eyelid)
NOSTRIL_LANDMARKS = [4, 5]  # Hai lỗ mũi (gần mũi)
CHIN_LANDMARK = 152  # Điểm thấp nhất của cằm

def process_image(image_path):
    # Đọc ảnh từ file
    frame = cv2.imread(image_path)
    if frame is None:
        return None, None, None 

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False

    # Khởi tạo FaceMesh
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:

        # Dự đoán mesh
        results = face_mesh.process(rgb_frame)

        rgb_frame.flags.writeable = True
        frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Lấy tọa độ các điểm để phân chia
                # 1. Ranh giới mắt (vùng 1 và 2) - dùng đỉnh mắt
                eye_top_left = face_landmarks.landmark[EYE_TOP_LANDMARKS[0]]
                eye_top_right = face_landmarks.landmark[EYE_TOP_LANDMARKS[1]]
                eye_top_y = int(min(eye_top_left.y, eye_top_right.y) * h)

                # 2. Ranh giới mũi (vùng 2 và 3) - dùng lỗ mũi, dịch xuống 17 đơn vị
                nostril_left = face_landmarks.landmark[NOSTRIL_LANDMARKS[0]]
                nostril_right = face_landmarks.landmark[NOSTRIL_LANDMARKS[1]]
                nostril_y_base = int(max(nostril_left.y, nostril_right.y) * h)
                nostril_y = min(nostril_y_base + 17, h - 1)

                # Tính chiều cao của phần 1 (trán: từ đỉnh đầu đến mắt)
                forehead_top = face_landmarks.landmark[10]
                forehead_top_y = int(forehead_top.y * h)
                part1_height = eye_top_y - forehead_top_y  # Đảm bảo chiều cao là dương

                # Tính chiều cao của phần 2 (từ mắt đến mũi)
                part2_height = nostril_y - eye_top_y

                # Trả về kết quả
                return frame, part1_height, part2_height

    return frame, None, None  

# Hàm phân tích loại trán dựa trên tỷ lệ
def analyze_forehead(part1_height, part2_height):
    if part1_height >= (4/5) * part2_height:
        return "Hình dáng trán: Trán rộng, cao."
    elif part1_height < (2/5) * part2_height:
        return "Hình dáng trán: Trán hẹp, thấp."
    else:
        return "Hình dáng trán: Trán bình thường (vuông vức, cân đối)"

# Hàm chính để phân tích trán
def predict_foreheadshape(image_path):
    frame, part1_height, part2_height = process_image(image_path)

    if frame is None:
        forehead_type = "Không thể đọc được ảnh"
    elif part1_height is None or part2_height is None:
        forehead_type = "Không phát hiện khuôn mặt"
    else:
        # Phân tích loại trán
        forehead_type = analyze_forehead(part1_height, part2_height)
    return forehead_type