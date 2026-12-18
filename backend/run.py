"""Run the API using Render PORT/0.0.0.0 in production or localhost in development."""
import os
import uvicorn

from app.core.config import BACKEND_PORT


if __name__ == "__main__":
    is_prod = bool(os.getenv("PORT") or os.getenv("RENDER"))
    host = os.getenv("HOST", "0.0.0.0" if is_prod else "127.0.0.1")
    uvicorn.run("app.main:app", host=host, port=BACKEND_PORT, reload=not is_prod)
