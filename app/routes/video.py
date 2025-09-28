import os, cv2, uuid
from fastapi import APIRouter, UploadFile, File
from app.model import model
from app.utils import draw_boxes

router = APIRouter()

OUTPUT_DIR = "runs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

@router.post("/upload-video/")
async def upload_video(file: UploadFile = File(...)):
    # Save uploaded file
    input_path = os.path.join(OUTPUT_DIR, f"input_{uuid.uuid4()}.mp4")
    with open(input_path, "wb") as f:
        f.write(await file.read())

    # Open video
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out_path = os.path.join(OUTPUT_DIR, f"output_{uuid.uuid4()}.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, conf=0.25, verbose=False)
        frame = draw_boxes(frame, results, model)
        out.write(frame)

    cap.release()
    out.release()
    return {"message": "Video processed", "output_path": out_path}
