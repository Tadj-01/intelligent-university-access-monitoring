# Intelligent University Access Monitoring System

An AI-powered university access monitoring system designed to support the monitoring, identification, and management of people and vehicles entering and moving within university facilities.

The project brings together computer vision, artificial intelligence, object detection, tracking, authorization management, and real-time monitoring.

## Project Objectives

- Detect and track people and vehicles.
- Study facial and gait recognition techniques.
- Read and process vehicle license plates.
- Manage authorized people and vehicles.
- Generate alerts for unauthorized access.
- Provide a centralized supervision dashboard.
- Evaluate system performance.
- Protect personal data and ensure secure processing.
- Integrate all modules into a unified system.

## Team Structure and Responsibilities

| Team | Module | Main Responsibility |
|---|---|---|
| SP01 | Video Input & Preprocessing | Video acquisition and frame preprocessing |
| SP02 | Person Detection | Detect people in video frames |
| SP03 | Person Tracking | Track detected people across frames |
| SP04 | Facial Recognition Study | Study and evaluate facial recognition |
| SP05 | Gait Recognition Study | Study and evaluate gait recognition |
| SP06 | Profiles & Authorizations | Manage user profiles and access permissions |
| SP07 | Vehicle Detection | Detect vehicles in video frames |
| SP08 | License Plate Reading | Detect and recognize license plates |
| SP09 | Vehicle Tracking & Counting | Track and count vehicles |
| SP10 | Vehicle Authorization | Verify vehicle access permissions |
| SP11 | Alert Generation | Generate alerts based on system events |
| SP12 | Supervision Dashboard | Develop the monitoring interface |
| SP13 | Performance Evaluation | Evaluate accuracy and system performance |
| SP14 | Data Protection & Security | Address privacy, security, and data protection |
| SP15 | Integration & Orchestration | Connect and coordinate all modules |

## Repository Structure

```text
intelligent-university-access-monitoring/
│
├── README.md
├── CONTRIBUTING.md
├── requirements.txt
│
├── docs/
│   ├── project-overview.md
│   ├── architecture.md
│   └── interfaces.md
│
├── shared/
│   └── data_structures/
│
├── modules/
│   ├── SP01_video_input/
│   ├── SP02_person_detection/
│   ├── SP03_person_tracking/
│   ├── SP04_facial_recognition/
│   ├── SP05_gait_recognition/
│   ├── SP06_profiles_authorizations/
│   ├── SP07_vehicle_detection/
│   ├── SP08_license_plate/
│   ├── SP09_vehicle_tracking/
│   ├── SP10_vehicle_authorization/
│   ├── SP11_alert_generation/
│   ├── SP12_dashboard/
│   ├── SP13_evaluation/
│   ├── SP14_data_protection/
│   └── SP15_integration/
│
└── tests/
    ├── unit/
    └── integration/
```

## How to Contribute

All teams contribute through GitHub Forks and Pull Requests.

1. Open this repository.
2. Click **Fork** to create your own copy.
3. Clone your fork to your computer.
4. Work inside your assigned module folder.
5. Commit and push your changes to your fork.
6. Open a Pull Request targeting this central repository.
7. Wait for review before your contribution is merged.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before starting development.

## Important Guidelines

- Work only on your assigned module.
- Keep your code organized and documented.
- Follow the shared interfaces and data structures.
- Do not push unfinished work directly to the central repository.
- Never upload passwords, API keys, private information, or identifiable university footage.
- Test your work before submitting a Pull Request.

## Collaboration

This repository is the central development space for all 15 project teams. Contributions are reviewed and integrated into the main branch to maintain consistency across the system.

**One project. Fifteen modules. One integrated system.**
