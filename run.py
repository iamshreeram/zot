import uvicorn
from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.app_host.strip(),   # strip whitespace from env vars
        port=settings.app_port,
        reload=False,
    )
