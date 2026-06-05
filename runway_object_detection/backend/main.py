import io
import os
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np

# Try to import ultralytics YOLO
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("WARNING: ultralytics package not found. Run in mock mode or install dependencies.")

app = FastAPI(
    title="Runway Foreign Object Detection API",
    description="A FastAPI backend wrapping a YOLOv8 model to detect foreign objects on runways.",
    version="1.0.0"
)

# Configure CORS so React (running on a different port) can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins in development
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Locate the trained YOLO model
MODEL_PATHS = [
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "runs", "detect", "train", "weights", "best.pt"),
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "best.pt"),
    "best.pt"
]

model = None
model_load_error = None

if ULTRALYTICS_AVAILABLE:
    for path in MODEL_PATHS:
        if os.path.exists(path):
            try:
                model = YOLO(path)
                print(f"Successfully loaded YOLO model from: {path}")
                break
            except Exception as e:
                model_load_error = str(e)
                print(f"Error loading model from {path}: {e}")
    
    if model is None:
        model_load_error = "Model weights file (best.pt) not found in expected locations."
        print(f"WARNING: {model_load_error}")
else:
    model_load_error = "ultralytics library is not installed."

@app.get("/api/health")
def health_check():
    """Verify backend and model status."""
    status = {
        "status": "healthy" if model is not None else "degraded",
        "ultralytics_installed": ULTRALYTICS_AVAILABLE,
        "model_loaded": model is not None,
    }
    if model is not None:
        status["model_names"] = model.names
    else:
        status["error"] = model_load_error or "Model not initialized"
    return status

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an image file, runs inference with the YOLO model,
    and returns detection stats and the annotated image (base64).
    """
    if not ULTRALYTICS_AVAILABLE:
        raise HTTPException(status_code=500, detail="Ultralytics YOLO library is not installed on this server.")
    
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail=f"Model is not loaded. Error: {model_load_error or 'Weights file not found.'}"
        )
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File uploaded is not an image.")

    try:
        # Read uploaded image bytes
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Convert PIL image to numpy array for ultralytics
        img_np = np.array(image)
        
        # Run YOLO inference
        results = model(img_np)
        result = results[0]
        
        # Process detections
        boxes_data = []
        if result.boxes is not None:
            for box in result.boxes:
                # Bounding box coordinates
                xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                conf = float(box.conf[0])     # Confidence score
                cls_id = int(box.cls[0])     # Class ID
                cls_name = result.names[cls_id] if result.names else f"class_{cls_id}"
                
                boxes_data.append({
                    "bbox": [round(c, 2) for c in xyxy],
                    "confidence": round(conf, 4),
                    "class_id": cls_id,
                    "class_name": cls_name
                })
        
        # Plot predictions on the image (returns BGR numpy array)
        annotated_frame = result.plot()
        
        # Convert BGR (OpenCV) back to RGB (PIL)
        # We can use numpy indexing [..., ::-1] to avoid depending on cv2
        rgb_frame = annotated_frame[..., ::-1]
        
        # Convert annotated frame back to JPEG base64 string
        annotated_pil = Image.fromarray(rgb_frame)
        buffered = io.BytesIO()
        annotated_pil.save(buffered, format="JPEG")
        base64_img = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        # Get speed statistics if available (in ms)
        speed = getattr(result, "speed", {})
        
        return {
            "success": True,
            "count": len(boxes_data),
            "boxes": boxes_data,
            "annotated_image": f"data:image/jpeg;base64,{base64_img}",
            "speed": {
                "preprocess": round(speed.get("preprocess", 0.0), 2),
                "inference": round(speed.get("inference", 0.0), 2),
                "postprocess": round(speed.get("postprocess", 0.0), 2)
            }
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
