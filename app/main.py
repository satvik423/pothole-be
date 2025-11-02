from fastapi import FastAPI
from app.routes import video, stream
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Pothole Detection API")
# ✅ Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  # If serve runs on port 3000
        "http://localhost:5000",  # If serve runs on port 5000
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Register routers
app.include_router(video.router, tags=["Video"])
app.include_router(stream.router, tags=["Live Stream"])
