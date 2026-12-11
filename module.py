
from pathlib import Path

modules = {
    "SP01_video_input": "Video Input & Preprocessing",
    "SP02_person_detection": "Person Detection",
    "SP03_person_tracking": "Person Tracking",
    "SP04_facial_recognition": "Facial Recognition Study",
    "SP05_gait_recognition": "Gait Recognition Study",
    "SP06_profiles_authorizations": "Profiles & Authorizations",
    "SP07_vehicle_detection": "Vehicle Detection",
    "SP08_license_plate": "License Plate Reading",
    "SP09_vehicle_tracking": "Vehicle Tracking & Counting",
    "SP10_vehicle_authorization": "Vehicle Authorization",
    "SP11_alert_generation": "Alert Generation",
    "SP12_dashboard": "Supervision Dashboard",
    "SP13_evaluation": "Performance Evaluation",
    "SP14_data_protection": "Data Protection & Security",
    "SP15_integration": "Integration & Orchestration",
}

for folder, title in modules.items():
    path = Path("modules") / folder
    path.mkdir(parents=True, exist_ok=True)

    content = f"""# {title}

## Overview
This module is part of the Intelligent University Access Monitoring System.

## Responsibilities
Develop and document the assigned module.

## Directory Structure
- src/: Source code
- tests/: Unit and integration tests
- requirements.txt: Dependencies

## Implementation
To be completed by the assigned team.
"""

    (path / "README.md").write_text(content, encoding="utf-8")

print("Successfully created all 15 modules!")
