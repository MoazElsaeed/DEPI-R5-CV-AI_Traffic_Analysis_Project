# AI Traffic Analysis Project

A Streamlit application for vehicle detection, tracking, and traffic analysis using YOLO11s and BoT-SORT.

## 1. Project Overview

This project analyzes traffic videos by detecting and tracking vehicles, counting vehicles, measuring dwell time, and analyzing traffic congestion.

## 2. Project Structure

Make sure your project has the following structure:

```text
AI_Traffic_Analysis_Project/
│
├── app.py
├── requirements.txt
│
├── .streamlit/
│   └── config.toml
│
├── Models/
│   └── best.pt
│
├── Tracking/
│   └── botsort.yaml
│
└── outputs/
    ├── tracking_points_stable.csv
    ├── track_summary_stable.csv
    ├── path_history_stable.csv
    ├── vehicle_count_stable.csv
    ├── class_voting.csv
    ├── analysis.json
    └── Professional_Analysis_H264.mp4
```

### Folder Description

- `app.py`: Main application file.
- `requirements.txt`: Required Python libraries.
- `.streamlit/`: Application appearance and color settings.
- `Models/`: Contains the trained YOLO11s model.
- `Tracking/`: Contains BoT-SORT tracking settings.
- `outputs/`: Contains saved analysis results and the processed video.

## 3. Requirements

Before running the project, make sure you have:

- Python installed.
- An internet connection for installing the required libraries.
- An NVIDIA GPU for faster video processing (recommended, not required).

## 4. Installation (Windows)

Follow these steps:

**Step 1: Open the project folder**

Open the `AI_Traffic_Analysis_Project` folder.

**Step 2: Open the terminal**

Open PowerShell or CMD inside the project folder.

**Step 3: Install the required libraries**

Run:

```powershell
py -m pip install -r requirements.txt
```

Wait until the installation is complete.

## 5. Run the Application

To start the application, run:

```powershell
py -m streamlit run app.py
```

Streamlit will start the application.

Open the following address in your browser:

```text
http://localhost:8501
```

If the browser does not open automatically, copy the Local URL from the terminal and open it manually.

## 6. Important Notes

- Do not rename `best.pt` or move it out of the `Models` folder.
- Keep `botsort.yaml` inside the `Tracking` folder.
- Keep the saved results and processed video inside `outputs`.
- Keep `.streamlit/config.toml` in its correct location to preserve the application theme.
- Keep the terminal open while using the application.
- Press `Ctrl + C` in the terminal to stop the application.

## 7. Troubleshooting

**Python is not recognized**

Try:

```powershell
py --version
```

**Streamlit is not recognized**

Run the application using:

```powershell
py -m streamlit run app.py
```

OR:"If the following command doesn't work, try this alternative command:"

```powershell
python -m streamlit run app.py
```

**Missing model or tracker**

Check that these files exist:

```text
Models/best.pt
Tracking/botsort.yaml
```

**Application colors look incorrect**

Make sure this file exists:

```text
.streamlit/config.toml
```

Restart Streamlit after checking the file.