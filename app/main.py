from fastapi import FastAPI
from prometheus_client import Counter, Histogram, generate_latest
from fastapi.responses import Response
from app.routes import video, stream

app = FastAPI(title="Pothole Detection API")

# Register routers
app.include_router(video.router, tags=["Video"])
app.include_router(stream.router, tags=["Live Stream"])

# Metrics
REQUEST_COUNT = Counter("request_count", "Total requests")
RESPONSE_TIME = Histogram("response_time_seconds", "Response latency")

@app.middleware("http")
async def metrics_middleware(request, call_next):
    REQUEST_COUNT.inc()
    with RESPONSE_TIME.time():
        response = await call_next(request)
    return response

@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")
