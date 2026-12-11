# Shared Interfaces and Data Contracts

## 1. Purpose

This document defines the common data structures and communication conventions used by the 15 sub-projects.

Every team must follow these interfaces when exchanging information with other modules.

## 2. General Data Format

JSON is the default format for structured information exchanged between modules.

Every event should contain:

- `event_id`: Unique event identifier.
- `event_type`: Type of event.
- `timestamp`: Date and time in ISO 8601 format.
- `source_module`: Module that generated the event.
- `data`: Event-specific information.

Example:

```json
{
  "event_id": "evt_001",
  "event_type": "person_detected",
  "timestamp": "2026-12-11T10:30:00Z",
  "source_module": "SP02",
  "data": {}
}
```

## 3. Module Interfaces

### SP01 – Video Input & Preprocessing

Output:
- Video frames.
- Frame identifier.
- Timestamp.
- Camera identifier.

### SP02 – Person Detection

Input:
- Preprocessed video frames.

Output:
- Bounding boxes.
- Detection confidence.
- Frame identifier.
- Timestamp.

### SP03 – Person Tracking

Input:
- Person detections from SP02.

Output:
- Persistent tracking identifier.
- Bounding box.
- Frame identifier.
- Timestamp.

### SP04 – Facial Recognition Study

Input:
- Authorized facial image samples or detected face regions.

Output:
- Recognition evaluation results.
- Confidence measurements.
- Performance metrics.

### SP05 – Gait Recognition Study

Input:
- Authorized gait sequences or extracted movement features.

Output:
- Gait evaluation results.
- Confidence measurements.
- Performance metrics.

### SP06 – Profiles & Authorizations

Output:
- Profile identifiers.
- Access permissions.
- Authorization status.

### SP07 – Vehicle Detection

Input:
- Video frames.

Output:
- Vehicle bounding boxes.
- Vehicle category.
- Detection confidence.

### SP08 – License Plate Reading

Input:
- Detected vehicle regions.

Output:
- Extracted plate text.
- OCR confidence.
- Associated vehicle detection identifier.

### SP09 – Vehicle Tracking & Counting

Input:
- Vehicle detections.

Output:
- Vehicle tracking identifiers.
- Vehicle counts.
- Movement information.

### SP10 – Vehicle Authorization

Input:
- Vehicle identification information.
- Authorization records.

Output:
- Authorization status.
- Verification result.

### SP11 – Alert Generation

Input:
- Detection events.
- Tracking events.
- Authorization results.

Output:
- Alert identifier.
- Alert type.
- Severity.
- Timestamp.
- Related event identifier.

### SP12 – Supervision Dashboard

Input:
- System events.
- Alerts.
- Aggregated monitoring information.

Output:
- Monitoring visualizations.
- System status.
- Statistics.

### SP13 – Performance Evaluation

Input:
- Model predictions.
- Ground-truth annotations.
- Processing measurements.

Output:
- Accuracy metrics.
- Precision and recall.
- F1-score.
- Processing time.

### SP14 – Data Protection & Security

Responsibilities:
- Define data access policies.
- Review personal-data handling.
- Define retention and deletion rules.
- Document security risks.
- Recommend appropriate safeguards.

### SP15 – Integration & Orchestration

Responsibilities:
- Coordinate module integration.
- Define communication mechanisms.
- Validate interface compatibility.
- Manage the complete execution workflow.

## 4. Important Conventions

1. Use consistent field names across modules.
2. Include timestamps where relevant.
3. Use unique identifiers for detections, tracks, and events.
4. Document changes to shared interfaces.
5. Avoid exchanging unnecessary personal information.
6. Use synthetic or authorized sample data during development.

## 5. Interface Changes

Any proposed change to a shared data structure must be documented and communicated to the affected teams before integration.
