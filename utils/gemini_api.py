import requests
import json

def enhance_prediction_with_gemini(faceshape_result, lipshape_result, noseshape_result, foreheadshape_result, eyesshape_result):
    # URL Gemini API
    gemini_api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    gemini_api_key = "AIzaSyBnOCt0UqoV4hA1w-IMUM5ptRJiPBq0abI"  
    prompt = f"""
    Dựa vào kết quả feature của khuôn mặt dưới đây:
    {faceshape_result}
    {lipshape_result}
    {noseshape_result}
    {foreheadshape_result}
    {eyesshape_result}
    
    Hãy dự đoán nhân tướng của người này. Nói theo kiểu tích cực, nhẹ nhàng và tốt đẹp, không cần phải quá phức tạp. Hãy chỉ ra những điểm mạnh và đặc điểm nổi bật của họ dựa trên các đặc điểm khuôn mặt.
    Thêm ở cuối là "Lưu ý: Đây chỉ là dự đoán vui, không có cơ sở khoa học chính xác. Mọi người đều có những điểm mạnh và đặc điểm riêng biệt của mình."
    """

    data = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt
                    }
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
        
        if response.status_code == 200:
            return response.json()
        else:
            if response.status_code == 401:
                return {"error": "Unauthorized: API key is invalid or expired.", "status_code": response.status_code}
            else:
                return {"error": "Failed to get response from Gemini API", "status_code": response.status_code, "detail": response.text}
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}
