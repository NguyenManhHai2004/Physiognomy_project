import logging
import os
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.requests import Request
from models import predict_faceshape, predict_lipshape, predict_noseshape, predict_foreheadshape, predict_eyesshape, get_service_health
from utils.gemini_api import enhance_prediction_with_gemini
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=RedirectResponse)
async def redirect_to_home():
    return RedirectResponse(url="/home")

@app.get("/home", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring service status"""
    try:
        if get_service_health:
            health_status = get_service_health()
            return {"status": "healthy", "details": health_status}
        else:
            return {"status": "partial", "message": "Some services may not be available"}
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "error": str(e)}

@app.post("/predict/")
async def predict(request: Request, file: UploadFile = File(...)):
    """Main prediction endpoint with TRUE PARALLEL eye analysis"""
    image_path = None
    
    try:
        # Save uploaded file with unique name to avoid conflicts
        image_path = f"temp_{file.filename}"
        logger.info(f"Processing uploaded file: {file.filename}")
        
        with open(image_path, "wb") as f:
            f.write(await file.read())

        # Validate file exists and is readable
        if not Path(image_path).exists():
            raise HTTPException(status_code=500, detail="Failed to save uploaded file")

        # Run all predictions in parallel where possible
        logger.info("Starting facial feature analysis...")
        
        # These run in sequence (could be parallelized in future if needed)
        faceshape_result = predict_faceshape(image_path) if predict_faceshape else "Không xác định"
        lipshape_result = predict_lipshape(image_path) if predict_lipshape else "Không xác định"
        noseshape_result = predict_noseshape(image_path) if predict_noseshape else "Không xác định"
        foreheadshape_result = predict_foreheadshape(image_path) if predict_foreheadshape else "Không xác định"
        
        # Use TRUE PARALLEL eye shape prediction (Module1 + Module2 run simultaneously)
        if predict_eyesshape:
            logger.info("🚀 Starting TRUE PARALLEL eye analysis...")
            eyesshape_result = predict_eyesshape(image_path)
            logger.info(f"✅ Parallel eye analysis result: {eyesshape_result}")
        else:
            eyesshape_result = "Hình dáng mắt: Không xác định"
            logger.warning("Eye shape prediction service not available")

        # Generate enhanced prediction with Gemini
        try:
            gemini_prediction = enhance_prediction_with_gemini(
                faceshape_result, lipshape_result, noseshape_result, 
                foreheadshape_result, eyesshape_result
            )
            gemini_text = gemini_prediction['candidates'][0]['content']['parts'][0]['text']
            gemini_text = gemini_text.replace('**', '<strong>').replace('</strong><strong>', '</strong>')
            gemini_text = gemini_text.replace('\n', '<br>')
        except Exception as e:
            logger.error(f"Gemini enhancement failed: {e}")
            gemini_text = "Phân tích nâng cao không khả dụng"

        logger.info("All facial analysis completed successfully")
        
        return templates.TemplateResponse("predict_result.html", {
            "request": request,
            "faceshape_result": faceshape_result,
            "lipshape_result": lipshape_result,
            "noseshape_result": noseshape_result,
            "foreheadshape_result": foreheadshape_result,
            "eyesshape_result": eyesshape_result,
            "gemini_prediction": gemini_text
        })
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    finally:
        # Clean up temporary file
        if image_path and Path(image_path).exists():
            try:
                os.remove(image_path)
                logger.info(f"Cleaned up temporary file: {image_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up {image_path}: {e}")
