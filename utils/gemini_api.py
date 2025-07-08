# import requests
# import json

# def enhance_prediction_with_gemini(faceshape_result, lipshape_result, noseshape_result, foreheadshape_result, eyesshape_result):
#     # URL Gemini API
#     gemini_api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
#     gemini_api_key = "AIzaSyCvM5krjNNYdPs_l7L0CvGZ4UDbQBqw01U"  
#     prompt = f"""
#     Dựa vào kết quả feature của khuôn mặt dưới đây:
#     {faceshape_result}
#     {lipshape_result}
#     {noseshape_result}
#     {foreheadshape_result}
#     {eyesshape_result}
    
#     Hãy dự đoán nhân tướng của người này. Nói theo kiểu tích cực, nhẹ nhàng và tốt đẹp, không cần phải quá phức tạp. Hãy chỉ ra những điểm mạnh và đặc điểm nổi bật của họ dựa trên các đặc điểm khuôn mặt.
#     Thêm ở cuối là "Lưu ý: Đây chỉ là dự đoán vui, không có cơ sở khoa học chính xác. Mọi người đều có những điểm mạnh và đặc điểm riêng biệt của mình."
#     """

#     data = {
#         "contents": [
#             {
#                 "parts": [
#                     {
#                         "text": prompt
#                     }
#                 ]
#             }
#         ]
#     }

#     headers = {
#         "Content-Type": "application/json"
#     }

#     try:
#         response = requests.post(
#             f"{gemini_api_url}?key={gemini_api_key}",
#             json=data,
#             headers=headers
#         )
        
#         if response.status_code == 200:
#             return response.json()
#         else:
#             if response.status_code == 401:
#                 return {"error": "Unauthorized: API key is invalid or expired.", "status_code": response.status_code}
#             else:
#                 return {"error": "Failed to get response from Gemini API", "status_code": response.status_code, "detail": response.text}
#     except requests.exceptions.RequestException as e:
#         return {"error": str(e)}

import requests
import json

def enhance_prediction_with_gemini(faceshape_result, lipshape_result, noseshape_result, foreheadshape_result, eyesshape_result):
    gemini_api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    gemini_api_key = "AIzaSyCvM5krjNNYdPs_l7L0CvGZ4UDbQBqw01U"  # 🔐 Đổi API Key ở file .env nếu dùng production

    prompt = f"""
    Dưới đây là các đặc điểm khuôn mặt của một người:
    - Khuôn mặt: {faceshape_result}
    - Mắt: {eyesshape_result}
    - Mũi: {noseshape_result}
    - Môi: {lipshape_result}
    - Trán: {foreheadshape_result}

    Hãy dự đoán tính cách và vận mệnh của người này một cách nhẹ nhàng, tích cực và sâu sắc. Đừng quá phức tạp. Nêu rõ điểm mạnh và đặc điểm nổi bật.

    Cuối cùng, thêm dòng:
    "Lưu ý: Đây chỉ là dự đoán vui, không có cơ sở khoa học chính xác. Mọi người đều có những điểm mạnh và đặc điểm riêng biệt của mình."
    """

    data = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }

    headers = {
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(
            f"{gemini_api_url}?key={gemini_api_key}",
            json=data,
            headers=headers
        )
        response.raise_for_status()
        response_data = response.json()

        # Kiểm tra cấu trúc hợp lệ
        candidates = response_data.get('candidates')
        if candidates and 'content' in candidates[0]:
            return candidates[0]['content']['parts'][0]['text']
        else:
            return "Gemini API không trả về kết quả dự đoán hợp lệ."
    except requests.exceptions.RequestException as e:
        return f"Lỗi khi gọi Gemini API: {str(e)}"
