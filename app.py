# from fastapi import FastAPI, UploadFile, File
# from fastapi.responses import HTMLResponse, RedirectResponse
# from fastapi.templating import Jinja2Templates
# from fastapi.staticfiles import StaticFiles
# from starlette.requests import Request
# from models import predict_faceshape, predict_lipshape, predict_noseshape, predict_foreheadshape, predict_eyesshape
# from utils.gemini_api import enhance_prediction_with_gemini
# from pydantic import BaseModel

# app = FastAPI()

# app.mount("/static", StaticFiles(directory="static"), name="static")

# templates = Jinja2Templates(directory="templates")

# @app.get("/", response_class=RedirectResponse)
# async def redirect_to_home():
#     return RedirectResponse(url="/home")

# @app.get("/home", response_class=HTMLResponse)
# async def read_root(request: Request):
#     return templates.TemplateResponse("home.html", {"request": request})

# @app.post("/predict/")
# async def predict(request: Request, file: UploadFile = File(...)):
#     image_path = f"temp_{file.filename}"
#     with open(image_path, "wb") as f:
#         f.write(await file.read())

    
#     faceshape_result = predict_faceshape(image_path)
#     lipshape_result = predict_lipshape(image_path)
#     noseshape_result = predict_noseshape(image_path)
#     foreheadshape_result = predict_foreheadshape(image_path)
#     eyesshape_result = predict_eyesshape(image_path)

   
#     gemini_prediction = enhance_prediction_with_gemini(
#         faceshape_result, lipshape_result, noseshape_result, foreheadshape_result, eyesshape_result
#     )
#     gemini_text = gemini_prediction['candidates'][0]['content']['parts'][0]['text']
#     gemini_text = gemini_text.replace('**', '<strong>').replace('</strong><strong>', '</strong>')
#     gemini_text = gemini_text.replace('\n', '<br>')
#     return templates.TemplateResponse("predict_result.html", {
#         "request": request,
#         "faceshape_result": faceshape_result,
#         "lipshape_result": lipshape_result,
#         "noseshape_result": noseshape_result,
#         "foreheadshape_result": foreheadshape_result,
#         "eyesshape_result": eyesshape_result,
#         "gemini_prediction": gemini_text
#     })
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.requests import Request
from models import predict_faceshape, predict_lipshape, predict_noseshape, predict_foreheadshape, predict_eyesshape
from utils.gemini_api import enhance_prediction_with_gemini
import os

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=RedirectResponse)
async def redirect_to_home():
    return RedirectResponse(url="/home")

@app.get("/home", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})

@app.post("/predict/")
async def predict(request: Request, file: UploadFile = File(...)):
    image_path = f"temp_{file.filename}"
    with open(image_path, "wb") as f:
        f.write(await file.read())

    try:
        # Feature prediction
        faceshape_result = predict_faceshape(image_path)
        lipshape_result = predict_lipshape(image_path)
        noseshape_result = predict_noseshape(image_path)
        foreheadshape_result = predict_foreheadshape(image_path)
        eyesshape_result = predict_eyesshape(image_path)

        # Gemini prediction (string already returned)
        gemini_text = enhance_prediction_with_gemini(
            faceshape_result, lipshape_result,
            noseshape_result, foreheadshape_result,
            eyesshape_result
        )

        # Sanitize HTML formatting
        gemini_text = gemini_text.replace('**', '<strong>').replace('</strong><strong>', '</strong>')
        gemini_text = gemini_text.replace('\n', '<br>')

        return templates.TemplateResponse("predict_result.html", {
            "request": request,
            "faceshape_result": faceshape_result,
            "lipshape_result": lipshape_result,
            "noseshape_result": noseshape_result,
            "foreheadshape_result": foreheadshape_result,
            "eyesshape_result": eyesshape_result,
            "gemini_prediction": gemini_text
        })
    finally:
        # Clean up temp file
        if os.path.exists(image_path):
            os.remove(image_path)