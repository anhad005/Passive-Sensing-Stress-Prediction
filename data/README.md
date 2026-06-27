# Data Directory

## Overview

This directory holds the StudentLife dataset in raw, processed, and feature-engineered forms.
**Raw and processed data are excluded from version control** (see `.gitignore`).

## Obtaining the Data

1. Visit the StudentLife dataset page: [https://studentlife.cs.dartmouth.edu/](https://studentlife.cs.dartmouth.edu/)
2. Download the dataset and prepare a CSV file with the following schema.
3. Place the file at `data/raw/studentlife_real_dataset.csv`.

## Expected CSV Schema

| Column | Type | Description |
|--------|------|-------------|
| `uid` | string | Student identifier (e.g., "u00", "u01", …) |
| `date` | date | Observation date (YYYY-MM-DD) |
| `label` | int | Stress class: 0=Low, 1=Moderate, 2=High |
| `stress_score` | float | Continuous stress rating |
| `activity_mean` | float | Mean physical activity level |
| `audio_mean` | float | Mean ambient audio level |
| `call_count` | int | Number of phone calls |
| `sms_count` | int | Number of SMS messages |
| `conversation_count` | int | Number of detected conversations |
| `conversation_duration_mean` | float | Mean conversation duration (s) |
| `unlock_count` | int | Phone unlock count |
| … | … | Additional sensor features |

## Directory Structure

```
data/
├── README.md           # This file
├── raw/                # Original download (gitignored)
│   └── studentlife_real_dataset.csv
├── processed/          # After preprocessing (gitignored)
│   └── studentlife_processed.csv
└── feature_matrix/     # After feature engineering (gitignored)
    └── studentlife_engineered.csv
```

## Data Statistics

| Property | Value |
|----------|-------|
| N students | 49 |
| Study duration | ~10 weeks |
| Label classes | 3 (Low / Moderate / High) |
