import cv2
import mediapipe as mp
import numpy as np
from math import sqrt
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)

EYE_TOP_LANDMARKS = [159, 386]  
EYE_BOTTOM_LANDMARKS = [145, 374]  
NOSTRIL_LANDMARKS = [4, 5]  
CHIN_LANDMARK = 152  

def calculate_distance_2d(point1, point2, width, height):
    x1, y1 = point1.x * width, point1.y * height
    x2, y2 = point2.x * width, point2.y * height
    return sqrt((x2 - x1)**2 + (y2 - y1)**2)

def check_alar_symmetry(landmarks, width, height):
    left_alar_distance = calculate_distance_2d(landmarks[4], landmarks[129], width, height)  
    right_alar_distance = calculate_distance_2d(landmarks[4], landmarks[358], width, height)  
    symmetry_deviation = abs(left_alar_distance - right_alar_distance)
    return symmetry_deviation, left_alar_distance, right_alar_distance

def predict_noseshape(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return "Không thể đọc ảnh. Vui lòng kiểm tra đường dẫn!"

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        height, width, _ = image.shape

        nasal_tip_to_lip = calculate_distance_2d(landmarks[1], landmarks[0], width, height)  
        nasion_to_lip = calculate_distance_2d(landmarks[8], landmarks[0], width, height)  
        normalized_ratio = nasal_tip_to_lip / nasion_to_lip 
        nasal_height = calculate_distance_2d(landmarks[168], landmarks[2], width, height)  
        alar_width = calculate_distance_2d(landmarks[129], landmarks[358], width, height)  
        alar_nasal_ratio = alar_width / nasal_height 
        symmetry_deviation, left_alar_distance, right_alar_distance = check_alar_symmetry(landmarks, width, height) 
        nasal_index = (alar_width / nasal_height) * 100

        nose_type = "Mũi Tẹt"
        if nasal_index <= 0.65:
            nose_type = "Mũi Cao (Dọc Dừa)"
        elif normalized_ratio >= 0.27: 
            nose_type = "Mũi Hếch"           
        elif (0.8 <= alar_nasal_ratio <= 1.2 and symmetry_deviation < 5): 
            nose_type = "Mũi Rồng"
        elif normalized_ratio <= 0.22:
            nose_type = "Mũi Chim Ưng"
        else:
            nose_type = "Mũi Tẹt"     

        return f"Hình dáng mũi: {nose_type}"

    else:
        return "Không phát hiện được khuôn mặt hoặc landmark."  
