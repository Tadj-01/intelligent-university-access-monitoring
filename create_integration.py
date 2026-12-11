
from pathlib import Path

files = {
    "app/__init__.py": "",
    "app/main.py": '''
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
''',

    "app/config.py": '''
PROJECT_NAME = "Intelligent University Access Monitoring System"
VERSION = "0.1.0"
DEBUG = True
''',

    "integration/__init__.py": "",
    "integration/registry.py": '''
MODULES = {
    "SP01": "Video Input & Preprocessing",
    "SP02": "Person Detection",
    "SP03": "Person Tracking",
    "SP04": "Facial Recognition Study",
    "SP05": "Gait Recognition Study",
    "SP06": "Profiles & Authorizations",
    "SP07": "Vehicle Detection",
    "SP08": "License Plate Reading",
    "SP09": "Vehicle Tracking & Counting",
    "SP10": "Vehicle Authorization",
    "SP11": "Alert Generation",
    "SP12": "Supervision Dashboard",
    "SP13": "Performance Evaluation",
    "SP14": "Data Protection & Security",
    "SP15": "Integration & Orchestration",
}

def get_modules():
    return MODULES
''',

    "tests/test_integration.py": '''
from integration.registry import get_modules

def test_all_15_modules_are_registered():
    modules = get_modules()
    assert len(modules) == 15
    assert "SP14" in modules
    assert "SP15" in modules
'''
}

for filename, content in files.items():
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\\n", encoding="utf-8")

print(f"Created {len(files)} integration files.")
