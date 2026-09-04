from fastapi import FastAPI

from backend.routes.capture import router as capture_router
from backend.routes.confirm import router as confirm_router
from backend.routes.ask import router as ask_router


app = FastAPI(title="Decision Memory API")

app.include_router(capture_router)
app.include_router(confirm_router)
app.include_router(ask_router)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}
