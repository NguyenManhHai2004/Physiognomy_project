import cv2
import mediapipe as mp
import math

# Hàm tính khoảng cách Euclid
def euclid(p1, p2):
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)*1000

# Hàm tính khoảng cách giữa các điểm
def calc_dist(landmarks, i, j):
    return euclid(landmarks[i], landmarks[j])

# Hàm tính các đo đạc của môi
def get_lip_measurements(landmarks):
    return {
        "lip_length": calc_dist(landmarks, 291, 61),
        "up_left": calc_dist(landmarks, 37, 82),
        "up_mid": calc_dist(landmarks, 0, 13),
        "up_right": calc_dist(landmarks, 267, 312),
        "down_left": calc_dist(landmarks, 87, 84),
        "down_mid": calc_dist(landmarks, 14, 17),
        "down_right": calc_dist(landmarks, 317, 314)
    }

# Kiểm tra môi dạng Flame
def is_flame_lip(m):
    condition1 = m["up_left"] / m["lip_length"] < 0.28  and m["up_left"] / m["lip_length"] > 0.18
    condition2 = m["up_right"] / m["lip_length"] < 0.28
    condition3 = m["up_mid"] / m["down_mid"] < 0.8
    return condition1 and condition2 and condition3

# Kiểm tra môi dạng Pig
def is_pig_lip(m):
    condition1 = m["up_left"] / m["lip_length"] > 0.3  
    condition2 = m["up_right"] / m["lip_length"] >0.3
    condition3 = (m["up_left"] - m["down_left"]) / m["lip_length"] >0.01
    condition4 = (m["up_right"] - m["down_right"]) / m["lip_length"] >0.01
    return condition1 and condition2 and condition3 and condition4

# Kiểm tra môi dạng Boat
def is_boat_lip(m):
    return (m["up_left"] / m["lip_length"] < 0.2 and
            abs(m["up_left"] - m["up_right"]) / m["up_left"] < 0.05)

# Kiểm tra môi dạng Square
def is_square_lip(m):
    return m["lip_length"] / (m["up_mid"] + m["down_mid"]) >= 2

# Kiểm tra môi dạng Square Shape
def is_square_shape_lip(m):
    return (m["lip_length"] / (m["up_left"] + m["down_left"]) >= 1.4 and
            m["lip_length"] / (m["up_right"] + m["down_right"]) >= 1.4)

# Hàm xác định loại môi
def identify_lip_type(m):
    if is_flame_lip(m):
        return "Môi dạng lửa"
    elif is_pig_lip(m):
        return "Môi dạng heo"
    elif is_boat_lip(m):
        return "Môi dạng thuyền"
    elif is_square_lip(m):
        return "Môi vuông"
    elif is_square_shape_lip(m):
        return "Môi hình vuông"
    else:
        return "Môi cân đối"

def predict_lipshape(image_path):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:
        results = face_mesh.process(img_rgb)
        if results.multi_face_landmarks:
            landmarks = [(lm.x, lm.y) for lm in results.multi_face_landmarks[0].landmark]
            m = get_lip_measurements(landmarks)
            lip_type = identify_lip_type(m)
            return f"Hình dáng môi: {lip_type}"
        else:
            return "Hình dáng môi: Không phát hiện khuôn mặt"
