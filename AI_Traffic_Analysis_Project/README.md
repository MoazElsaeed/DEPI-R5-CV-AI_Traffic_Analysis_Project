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
├── Setup.bat
├── Start_Project.bat
├── traffic_icon.ico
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
    ├── Professional_Analysis_H264.mp4
    ├── <video_name>_analysis/   (uploaded videos)
    └── sequences/               (uploaded image folders)
```

### Folder Description

- `app.py`: Main application file.
- `requirements.txt`: Required Python libraries.
- `Setup.bat`: Installs the required libraries (Windows).
- `Start_Project.bat`: Starts the application with a double-click (Windows).
- `traffic_icon.ico`: Optional icon for a desktop shortcut.
- `.streamlit/`: Optional Streamlit settings. Light and dark colors are defined in `app.py`.
- `Models/`: Contains the trained YOLO11s model.
- `Tracking/`: Contains BoT-SORT tracking settings.
- `outputs/`: Contains saved analysis results and the processed video.

## 3. Requirements

Before running the project, make sure you have:

- Python installed.
- An internet connection for installing the required libraries.
- An NVIDIA GPU for faster video processing (recommended, not required).

## 4. Installation (Windows)

1. Install Python from python.org and tick **Add Python to PATH**.
2. Double-click `Setup.bat` once, while connected to the internet.
3. Wait until **Setup finished** appears.

Manual alternative (run inside the project folder):

```powershell
py -m pip install -r requirements.txt
```

## 5. Run the Application

Double-click `Start_Project.bat`, or run:

```powershell
py -m streamlit run app.py
```
Alternatively, if the command above doesn't work, try:

```powershell
python -m streamlit run app.py
```

The application opens at `http://localhost:8501`. If the browser does not open, copy the Local URL from the terminal.

### Pages

- **Dashboard:** Summary metrics and charts. If the CSV files are not directly inside `outputs/`, it shows the newest complete saved analysis.
- **Existing Results:** Browse saved videos and sequences.
- **Upload New Video:** Analyze an MP4, AVI, MOV, or MKV file (200 MB limit by default), then download the CSV results.
- **Upload Sequence Folder:** Analyze a folder of ordered image frames, then download the CSV results.

Use the 🌙 / ☀️ button in the top bar to switch themes. The choice is kept while moving between pages and resets when the browser is refreshed.

## 6. Important Notes

- Do not rename `best.pt` or move it out of the `Models` folder.
- Keep `botsort.yaml` inside the `Tracking` folder.
- Keep `app.py` and the `.bat` files together in the project folder.
- To create a desktop icon, make a shortcut to `Start_Project.bat`; do not move the file itself.
- Keep the terminal window open while using the application. Press `Ctrl + C` to stop it.
- When sharing the project, do not include `venv` or `.venv`.

## 7. Troubleshooting

**Python is not found:** Reinstall Python with **Add Python to PATH** ticked, then run `Setup.bat`.

**Streamlit is not found:** Run `Setup.bat` again and check for errors.

**`DLL load failed` or a `c10.dll` error:** Install Microsoft Visual C++ Redistributable (x64).

**Missing model or tracker:** Check that these files exist:

```text
Models/best.pt
Tracking/botsort.yaml
```
