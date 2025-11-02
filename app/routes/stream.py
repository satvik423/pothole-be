import os, cv2, uuid
import numpy as np
from fastapi import APIRouter, UploadFile, File
from fastapi.responses import StreamingResponse
from app.model import model
from app.utils import draw_boxes
streams = {}
stream_stats = {}
router = APIRouter()

OUTPUT_DIR = "runs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
streams = {}

@router.post("/stream-video/")
async def stream_video(file: UploadFile = File(...)):
    input_path = os.path.join(OUTPUT_DIR, f"input_{uuid.uuid4()}.mp4")
    with open(input_path, "wb") as f:
        f.write(await file.read())

    stream_id = str(uuid.uuid4())
    streams[stream_id] = input_path
    cap = cv2.VideoCapture(input_path)
    ret, frame = cap.read()
    num_potholes = 0
    avg_conf = 0.0
    fps = 0.0
    if ret:
        results = model.predict(frame, conf=0.25, verbose=False)
        num_potholes = sum(len(r.boxes) for r in results)
        avg_conf = np.mean([box.conf[0].item() for r in results for box in r.boxes]) if num_potholes > 0 else 0.0
        fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"Stream ID: {stream_id}, Potholes: {num_potholes}, Avg Conf: {avg_conf:.2f}, FPS: {fps:.2f}")
    return {
        "stream_url": f"/stream-video/{stream_id}",
        "potholes_detected": num_potholes,
        "confidence_score": f"{avg_conf*100:.1f}%",
        "fps": int(fps)
    }
    # return {"stream_url": f"/stream-video/{stream_id}"}


@router.get("/stream-video/{stream_id}")
async def get_stream(stream_id: str):
    input_path = streams.get(stream_id)
    if not input_path:
        return {"error": "Invalid stream id"}

    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out_path = os.path.join(OUTPUT_DIR, f"output_{uuid.uuid4()}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    def generate():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=0.25, verbose=False)
            annotated = draw_boxes(frame, results, model)
            out.write(annotated)

            # Compute dynamic metrics for this frame
            num_potholes = sum(len(r.boxes) for r in results)
            avg_conf = np.mean([box.conf[0].item() for r in results for box in r.boxes]) if num_potholes > 0 else 0.0
            fps_current = cap.get(cv2.CAP_PROP_FPS)

            print(f"Stream ID: {stream_id}, Potholes: {num_potholes}, Avg Conf: {avg_conf:.2f}, FPS: {fps_current:.2f}")

            # Yield the frame
            _, buffer = cv2.imencode(".jpg", annotated)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )


        cap.release()
        out.release()

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")
