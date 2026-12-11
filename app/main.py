
from fastapi import FastAPI

app = FastAPI(
    title="Intelligent University Access Monitoring System",
    description="Central application for the university access monitoring project",
    version="0.1.0"
)


@app.get("/")
def home():
    return {
        "project": "Intelligent University Access Monitoring System",
        "status": "running",
        "version": "0.1.0"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
