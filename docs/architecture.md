# System Architecture

## 1. Introduction

The Intelligent University Access Monitoring System is designed as a modular application composed of 15 cooperating sub-projects.

Each module has a defined responsibility and communicates with other modules through documented interfaces.

The architecture separates video processing, detection, tracking, authorization, monitoring, security, and integration.

## 2. Main Processing Pipeline

### Stage 1 — Video Acquisition

**SP01: Video Input & Preprocessing**

- Receives video streams or authorized sample videos.
- Extracts individual frames.
- Applies preprocessing when required.
- Provides frame identifiers and timestamps.

### Stage 2 — Person Processing

**SP02: Person Detection**

- Detects people in video frames.
- Produces bounding boxes and confidence scores.

**SP03: Person Tracking**

- Associates detections across consecutive frames.
- Assigns tracking identifiers.

**SP04: Facial Recognition Study**

- Studies facial recognition approaches.
- Evaluates recognition performance using authorized datasets.

**SP05: Gait Recognition Study**

- Studies gait-based recognition approaches.
- Evaluates movement-based recognition techniques using authorized datasets.

### Stage 3 — Vehicle Processing

**SP07: Vehicle Detection**

- Detects vehicles.
- Classifies vehicle categories.
- Produces bounding boxes and confidence scores.

**SP08: License Plate Reading**

- Processes detected vehicle regions.
- Performs license plate localization and text recognition.

**SP09: Vehicle Tracking & Counting**

- Associates vehicle detections across frames.
- Maintains tracking identifiers.
- Calculates vehicle counts.

**SP10: Vehicle Authorization**

- Checks vehicle information against authorization records.
- Produces authorization results.

### Stage 4 — Profiles and Authorization

**SP06: Profiles & Authorizations**

- Manages profiles and permissions.
- Provides authorization information to relevant modules.
- Defines access-control rules.

### Stage 5 — Alerts and Monitoring

**SP11: Alert Generation**

- Processes relevant detection and authorization events.
- Generates alerts according to defined rules.

**SP12: Supervision Dashboard**

- Displays monitoring information.
- Presents alerts and system statistics.
- Provides an overview of system activity.

### Stage 6 — Evaluation and Protection

**SP13: Performance Evaluation**

- Evaluates detection and recognition performance.
- Measures precision, recall, F1-score, and processing time.

**SP14: Data Protection & Security**

- Defines data protection requirements.
- Reviews access control and data handling.
- Documents security risks and mitigation measures.

### Stage 7 — Integration

**SP15: Integration & Orchestration**

- Coordinates communication between modules.
- Defines integration mechanisms.
- Manages the system execution workflow.
- Tests compatibility between components.

SP15 is responsible for coordinating the complete architecture, not just the final processing stage.

## 3. Main Data Flow

```text
Video Sources
     |
     v
SP01: Video Input
     |
     +--------------------------+
     |                          |
     v                          v
SP02: Person Detection     SP07: Vehicle Detection
     |                          |
     v                          +----------+
SP03: Person Tracking                 |
     |                          SP08: Plate Reading
     |                               |
SP04 / SP05                          v
Recognition Studies             SP09: Vehicle Tracking
     |                               |
     +---------------+---------------+
                     |
                     v
              SP06 / SP10
          Profiles & Authorization
                     |
                     v
              SP11: Alerts
                     |
                     v
              SP12: Dashboard

SP13: Evaluates module performance.
SP14: Defines security and privacy requirements.
SP15: Coordinates integration and execution.
```

This is a logical representation. Actual connections may be adjusted during implementation.

## 4. Communication Principles

Modules should:

- Use the shared data structures whenever applicable.
- Exchange structured information using documented interfaces.
- Include timestamps and identifiers where relevant.
- Validate incoming data.
- Handle missing or invalid information safely.
- Avoid unnecessary dependencies between modules.

JSON is the default format for structured event exchange. Python interfaces may also be used when modules run within the same application.

## 5. Integration Strategy

Integration will take place progressively:

1. Validate each module independently.
2. Test communication between dependent modules.
3. Integrate person-processing components.
4. Integrate vehicle-processing components.
5. Connect authorization and alert generation.
6. Connect the supervision dashboard.
7. Run complete system tests.
8. Evaluate performance and reliability.

## 6. Security and Privacy

All modules must follow the data protection requirements established by SP14.

Development and testing should use synthetic or explicitly authorized datasets.

Access to sensitive information must be restricted, and personal data should not be retained longer than necessary.

Biometric recognition experiments must undergo appropriate privacy and authorization review before any operational deployment.

## 7. Architecture Evolution

This document describes the initial architecture.

Changes to module dependencies, communication formats, or shared interfaces must be documented and coordinated with the affected teams.
