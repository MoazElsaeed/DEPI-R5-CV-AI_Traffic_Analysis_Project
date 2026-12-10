
import streamlit as st
import pandas as pd
import numpy as np
import cv2
import re
import shutil
import subprocess
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

# Resolve all project resources relative to this app.py file.
# This keeps the project portable across Windows, macOS, and Linux.
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_PATH = PROJECT_DIR / "Models" / "best.pt"
TRACKER_PATH = PROJECT_DIR / "Tracking" / "botsort.yaml"
VIDEO_PATH = OUTPUT_DIR / "Professional_Analysis_H264.mp4"

# Create the output directory automatically on first launch.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)




st.set_page_config(
    page_title="AI Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

CSV_PATHS = {
    "tracking": OUTPUT_DIR / "tracking_points_stable.csv",
    "tracks": OUTPUT_DIR / "track_summary_stable.csv",
    "paths": OUTPUT_DIR / "path_history_stable.csv",
    "counts": OUTPUT_DIR / "vehicle_count_stable.csv",
    "voting": OUTPUT_DIR / "class_voting.csv",
}


@st.cache_data
def load_dashboard_data():
    missing = [name for name, path in CSV_PATHS.items() if not path.exists()]
    if missing:
        return None, missing

    data = {
        name: pd.read_csv(path)
        for name, path in CSV_PATHS.items()
    }

    required_columns = {
        "tracking": {"frame", "track_id", "stable_class"},
        "tracks": {"track_id", "stable_class", "track_duration_sec"},
        "counts": {"frame", "vehicle_count", "congestion_level"},
    }

    for name, columns in required_columns.items():
        absent = columns.difference(data[name].columns)
        if absent:
            raise ValueError(
                f"Missing columns in {CSV_PATHS[name].name}: {sorted(absent)}"
            )

    return data, []

PAGES = ["Dashboard", "Existing sequence or video", "Upload New Video"]

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"


def go_to(name):
    st.session_state.page = name


# ==========================================
# NEW VIDEO PROCESSING
# ==========================================

VEHICLE_COLORS = {
    "car": (255, 180, 60),
    "motor": (60, 220, 255),
    "van": (180, 100, 255),
    "truck": (80, 220, 120),
    "bus": (80, 220, 120),
    "tricycle": (255, 150, 80),
    "awning-tricycle": (180, 100, 255),
}
DESIGN = {
    "background": (25, 30, 38),
    "panel": (35, 42, 52),
    "text": (245, 245, 245),
    "muted": (180, 190, 200),
    "low": (70, 200, 100),
    "medium": (40, 190, 255),
    "high": (60, 70, 240),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


@st.cache_resource
def load_yolo_model(model_path_string):
    from ultralytics import YOLO
    return YOLO(model_path_string)


def safe_filename(filename):
    stem = Path(filename).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem or "uploaded_video"


def congestion_label(vehicle_count):
    if vehicle_count <= 25:
        return "Low"
    if vehicle_count <= 52:
        return "Medium"
    return "High"


def draw_professional_frame(frame, frame_number, detections, stable_classes,
                            trails, vehicle_count, congestion, dwell_times=None):
    """Draw the same dark-panel, colored-box visual language as the approved video."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    for det in detections:
        track_id = int(det["track_id"])
        stable_class = stable_classes.get(track_id, det["class_name"])
        color = VEHICLE_COLORS.get(stable_class, (200, 200, 200))
        x1, y1, x2, y2 = [int(det[k]) for k in ("x1", "y1", "x2", "y2")]

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        dwell_seconds = (dwell_times or {}).get(track_id, 0.0)
        label = f"{stable_class} | ID {track_id} | Dwell {dwell_seconds:.1f}s"
        (tw, th), baseline = cv2.getTextSize(label, FONT, 0.42, 1)
        label_y = max(0, y1 - th - baseline - 7)
        cv2.rectangle(canvas, (x1, label_y),
                      (min(width - 1, x1 + tw + 10), label_y + th + baseline + 7),
                      color, -1)
        cv2.putText(canvas, label, (x1 + 5, label_y + th + 2),
                    FONT, 0.42, (20, 24, 30), 1, cv2.LINE_AA)

    # Track trails
    for track_id, points in trails.items():
        if len(points) < 2:
            continue
        stable_class = stable_classes.get(track_id, "car")
        color = VEHICLE_COLORS.get(stable_class, (200, 200, 200))
        pts = np.asarray(points[-35:], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)

    # Top information panel
    overlay = canvas.copy()
    panel_h = 66
    cv2.rectangle(overlay, (0, 0), (width, panel_h), DESIGN["panel"], -1)
    cv2.addWeighted(overlay, 0.88, canvas, 0.12, 0, canvas)
    cv2.putText(canvas, "AI TRAFFIC INTELLIGENCE", (18, 27),
                FONT, 0.62, DESIGN["text"], 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Frame: {frame_number}", (18, 51),
                FONT, 0.45, DESIGN["muted"], 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Vehicles: {vehicle_count}", (width // 2 - 80, 39),
                FONT, 0.58, DESIGN["text"], 2, cv2.LINE_AA)

    level_color = {
        "Low": DESIGN["low"],
        "Medium": DESIGN["medium"],
        "High": DESIGN["high"],
    }.get(congestion, DESIGN["text"])
    (tw, _), _ = cv2.getTextSize(f"Traffic: {congestion}", FONT, 0.58, 2)
    cv2.putText(canvas, f"Traffic: {congestion}",
                (max(10, width - tw - 22), 39),
                FONT, 0.58, level_color, 2, cv2.LINE_AA)
    return canvas


def analyze_uploaded_video(video_path, run_dir, progress_bar, status_box):
    """Run YOLO11s + BoT-SORT, majority voting, feature extraction and video rendering."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model was not found: {MODEL_PATH}. Place best.pt inside the project Models folder."
        )

    if not TRACKER_PATH.exists():
        raise FileNotFoundError(
            f"BoT-SORT configuration was not found: {TRACKER_PATH}. "
            "Place botsort.yaml inside the project's Tracking folder."
        )

    model = load_yolo_model(str(MODEL_PATH))
    class_names = model.names
    if isinstance(class_names, list):
        class_names = dict(enumerate(class_names))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    records = []
    frame_detection_map = {}
    class_votes = defaultdict(list)
    track_frames = defaultdict(list)
    track_centers = defaultdict(list)

    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.track(
                source=frame,
                persist=True,
                tracker=str(TRACKER_PATH),
                conf=0.25,
                verbose=False,
            )
            frame_detections = []

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                if boxes.id is not None:
                    xyxy = boxes.xyxy.cpu().numpy()
                    ids = boxes.id.int().cpu().tolist()
                    cls_ids = boxes.cls.int().cpu().tolist()
                    confs = boxes.conf.cpu().tolist()

                    for box, track_id, class_id, confidence in zip(
                        xyxy, ids, cls_ids, confs
                    ):
                        class_name = str(class_names.get(class_id, class_id)).lower()
                        x1, y1, x2, y2 = map(float, box.tolist())
                        cx = (x1 + x2) / 2
                        cy = (y1 + y2) / 2

                        record = {
                            "frame": frame_index,
                            "track_id": int(track_id),
                            "class_id": int(class_id),
                            "class_name": class_name,
                            "confidence": float(confidence),
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "x": cx, "y": cy,
                        }
                        records.append(record)
                        frame_detections.append(record)
                        class_votes[int(track_id)].append(class_name)
                        track_frames[int(track_id)].append(frame_index)
                        track_centers[int(track_id)].append((cx, cy))

            frame_detection_map[frame_index] = frame_detections
            frame_index += 1

            if total_frames > 0:
                progress_bar.progress(
                    min(frame_index / total_frames, 1.0),
                    text=f"Detection and tracking: {frame_index:,}/{total_frames:,} frames",
                )
            elif frame_index % 10 == 0:
                status_box.info(f"Processed {frame_index:,} frames...")

    finally:
        cap.release()

    if not records:
        raise ValueError(
            "No tracked vehicles were detected. Check that the uploaded video contains "
            "vehicles and that MODEL_PATH points to the trained vehicle model."
        )

    # Majority voting: ties are resolved alphabetically, matching the existing workflow.
    stable_classes = {}
    voting_rows = []
    for track_id, votes in class_votes.items():
        counts = Counter(votes)
        max_votes = max(counts.values())
        winners = sorted([name for name, count in counts.items() if count == max_votes])
        stable_class = winners[0]
        ratio = max_votes / len(votes)
        stable_classes[track_id] = stable_class
        voting_rows.append({
            "track_id": track_id,
            "stable_class": stable_class,
            "majority_ratio": ratio,
            "total_observations": len(votes),
        })

    voting_df = pd.DataFrame(voting_rows)
    majority_ratio_map = dict(zip(voting_df["track_id"], voting_df["majority_ratio"]))
    stable_records = []
    for row in records:
        stable_row = dict(row)
        stable_row["stable_class"] = stable_classes[row["track_id"]]
        stable_row["majority_ratio"] = float(majority_ratio_map[row["track_id"]])
        stable_records.append(stable_row)
    tracking_df = pd.DataFrame(stable_records)

    # Track summary and path history
    summary_rows = []
    path_rows = []
    for track_id, frames in track_frames.items():
        first_frame, last_frame = min(frames), max(frames)
        points = track_centers[track_id]
        stable_class = stable_classes[track_id]
        summary_rows.append({
            "track_id": track_id,
            "stable_class": stable_class,
            "first_frame": first_frame,
            "last_frame": last_frame,
            "path_points": len(points),
            "track_duration_sec": (last_frame - first_frame + 1) / fps,
        })
        path_rows.append({
            "track_id": track_id,
            "stable_class": stable_class,
            "path_history": str([round(p[0], 2) for p in points]),
            "y_history": str([round(p[1], 2) for p in points]),
        })

    tracks_df = pd.DataFrame(summary_rows)
    paths_df = pd.DataFrame(path_rows)
    dwell_times = dict(zip(
        tracks_df["track_id"].astype(int),
        tracks_df["track_duration_sec"].astype(float),
    ))

    # Frame-level counts use unique tracked vehicle IDs in each frame.
    count_rows = []
    for frame_no in range(frame_index):
        count = len({
            item["track_id"] for item in frame_detection_map.get(frame_no, [])
        })
        count_rows.append({
            "frame": frame_no,
            "vehicle_count": count,
            "congestion_level": congestion_label(count),
        })
    counts_df = pd.DataFrame(count_rows)

    # Save the same stable-result CSV family used by the existing sequence.
    tracking_df.to_csv(run_dir / "tracking_points_stable.csv", index=False)
    tracks_df.to_csv(run_dir / "track_summary_stable.csv", index=False)
    paths_df.to_csv(run_dir / "path_history_stable.csv", index=False)
    counts_df.to_csv(run_dir / "vehicle_count_stable.csv", index=False)
    voting_df.to_csv(run_dir / "class_voting.csv", index=False)

    # Render a second pass so every box uses its final majority-voted class.
    cap = cv2.VideoCapture(str(video_path))
    output_video = run_dir / "Professional_Analysis.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the annotated output video.")

    trails = defaultdict(list)
    last_seen = {}
    MAX_MISSING_FRAMES = 30
    render_frame = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            detections = frame_detection_map.get(render_frame, [])
            for det in detections:
                track_id = int(det["track_id"])
                trails[track_id].append((int(det["x"]), int(det["y"])))
                last_seen[track_id] = render_frame

            # Remove trails for vehicles that have been missing for over 30 frames.
            expired_ids = [
                track_id
                for track_id, last_frame in last_seen.items()
                if render_frame - last_frame > MAX_MISSING_FRAMES
            ]
            for track_id in expired_ids:
                trails.pop(track_id, None)
                last_seen.pop(track_id, None)

            count_row = counts_df.iloc[render_frame]
            annotated = draw_professional_frame(
                frame=frame,
                frame_number=render_frame,
                detections=detections,
                stable_classes=stable_classes,
                trails=trails,
                vehicle_count=int(count_row["vehicle_count"]),
                congestion=str(count_row["congestion_level"]),
                dwell_times=dwell_times,
            )
            writer.write(annotated)
            render_frame += 1
            if frame_index > 0:
                progress_bar.progress(
                    min(render_frame / frame_index, 1.0),
                    text=f"Creating professional video: {render_frame:,}/{frame_index:,} frames",
                )
    finally:
        cap.release()
        writer.release()

    # Always convert MP4V to browser-compatible H.264 (required by many browsers).
    # Use system FFmpeg when available, otherwise use the FFmpeg bundled with
    # imageio-ffmpeg. This avoids silently returning an MP4V file that may not play.
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as exc:
            raise RuntimeError(
                "H.264 conversion requires FFmpeg. Install it with "
                "'python -m pip install imageio-ffmpeg', then rerun the app."
            ) from exc

    h264_video = run_dir / "Professional_Analysis_H264.mp4"
    conversion = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(output_video),
            "-c:v", "libx264", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(h264_video),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if conversion.returncode != 0 or not h264_video.exists() or h264_video.stat().st_size == 0:
        error_tail = conversion.stderr[-2000:] if conversion.stderr else "No FFmpeg error details."
        raise RuntimeError(f"H.264 conversion failed:\n{error_tail}")

    output_video = h264_video

    metadata = {
        "source_video": Path(video_path).name,
        "analyzed_frames": int(frame_index),
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "detector": "YOLO11s",
        "tracker": "BoT-SORT",
        "classification": "Majority Voting",
        "traffic_levels": ["Low", "Medium", "High"],
    }
    with open(run_dir / "analysis.json", "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=4)

    return {
        "video": output_video,
        "tracking": tracking_df,
        "tracks": tracks_df,
        "paths": paths_df,
        "counts": counts_df,
        "voting": voting_df,
        "fps": fps,
        "frames": frame_index,
        "width": width,
        "height": height,
    }


def sequence_result_files(result_dir):
    """Return the result-file paths for one saved analysis."""
    return {
        "tracking": result_dir / "tracking_points_stable.csv",
        "tracks": result_dir / "track_summary_stable.csv",
        "paths": result_dir / "path_history_stable.csv",
        "counts": result_dir / "vehicle_count_stable.csv",
        "voting": result_dir / "class_voting.csv",
    }


def discover_saved_sequences():
    """Find the original sequence and all analyses saved by the application."""
    sequences = {}

    # Original, pre-analyzed sequence (kept in its original location).
    if VIDEO_PATH.exists():
        sequences["AI Vehicle Traffic Analysis"] = {
            "video": VIDEO_PATH,
            "result_dir": OUTPUT_DIR,
            "source_name": "AI Vehicle Traffic Analysis",
        }

    # Newly uploaded sequences and videos are stored in individual run folders.
    candidate_dirs = []
    sequences_root = OUTPUT_DIR / "sequences"
    if sequences_root.exists():
        candidate_dirs.extend(path for path in sequences_root.iterdir() if path.is_dir())

    if OUTPUT_DIR.exists():
        candidate_dirs.extend(
            path for path in OUTPUT_DIR.iterdir()
            if path.is_dir() and path.name.endswith("_analysis")
        )

    for run_dir in sorted(set(candidate_dirs), key=lambda p: p.name.lower()):
        video_candidates = [
            run_dir / "Professional_Analysis_H264.mp4",
            run_dir / "Professional_Analysis.mp4",
        ]
        result_video = next((p for p in video_candidates if p.exists()), None)
        if result_video is None:
            continue

        metadata_path = run_dir / "analysis.json"
        source_name = run_dir.name
        if metadata_path.exists():
            try:
                with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                    source_name = json.load(metadata_file).get("source_video", source_name)
            except (OSError, json.JSONDecodeError):
                pass

        label = f"{source_name} — {run_dir.name}"
        sequences[label] = {
            "video": result_video,
            "result_dir": run_dir,
            "source_name": source_name,
        }

    return sequences


def load_sequence_metrics(result_dir):
    """Load metrics for the selected sequence without using the legacy cache."""
    files = sequence_result_files(result_dir)
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        return None, missing
    data = {name: pd.read_csv(path) for name, path in files.items()}
    return data, []


def process_uploaded_sequence(uploaded_file):
    """Persist and automatically analyze a newly uploaded sequence exactly once."""
    file_bytes = uploaded_file.getvalue()
    digest = hashlib.sha256(file_bytes).hexdigest()
    run_name = safe_filename(uploaded_file.name)
    run_dir = OUTPUT_DIR / "sequences" / f"{run_name}_{digest[:10]}"
    run_dir.mkdir(parents=True, exist_ok=True)

    input_video_path = run_dir / (
        f"original_{run_name}{Path(uploaded_file.name).suffix.lower()}"
    )

    # Preserve the original upload; never overwrite an existing source file.
    if not input_video_path.exists():
        input_video_path.write_bytes(file_bytes)

    required_outputs = [
        run_dir / "Professional_Analysis_H264.mp4",
        run_dir / "tracking_points_stable.csv",
        run_dir / "track_summary_stable.csv",
        run_dir / "path_history_stable.csv",
        run_dir / "vehicle_count_stable.csv",
        run_dir / "class_voting.csv",
        run_dir / "analysis.json",
    ]
    if not all(path.exists() and path.stat().st_size > 0 for path in required_outputs):
        progress = st.progress(0, text="Preparing sequence...")
        status = st.empty()
        status.info("Loading YOLO11s and starting BoT-SORT tracking...")
        analyze_uploaded_video(input_video_path, run_dir, progress, status)
        progress.progress(1.0, text="Sequence analysis completed.")
        status.success("Sequence analyzed and saved successfully.")

    return {
        "video": run_dir / "Professional_Analysis_H264.mp4",
        "result_dir": run_dir,
        "source_name": uploaded_file.name,
        "digest": digest,
    }



def natural_sort_key(value):
    """Sort frame filenames naturally (frame2 before frame10)."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(value))
    ]


def process_uploaded_image_sequence(uploaded_files):
    """Create a temporary video from a selected image folder and run the existing pipeline."""
    supported_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    image_files = [
        uploaded_file for uploaded_file in uploaded_files
        if Path(uploaded_file.name.replace("\\", "/")).suffix.lower() in supported_extensions
    ]
    if not image_files:
        raise ValueError("The selected folder does not contain supported image files.")

    image_files.sort(key=lambda uploaded_file: natural_sort_key(uploaded_file.name))

    # Hash both relative names and bytes so changed frames trigger a fresh analysis.
    digest_builder = hashlib.sha256()
    for uploaded_file in image_files:
        digest_builder.update(uploaded_file.name.encode("utf-8", errors="ignore"))
        digest_builder.update(uploaded_file.getvalue())
    digest = digest_builder.hexdigest()

    # Directory upload preserves relative paths in UploadedFile.name where supported.
    first_relative_path = Path(image_files[0].name.replace("\\", "/"))
    folder_name = first_relative_path.parent.name or "uploaded_sequence"
    run_name = safe_filename(folder_name)
    run_dir = OUTPUT_DIR / "sequences" / f"{run_name}_{digest[:10]}"
    run_dir.mkdir(parents=True, exist_ok=True)

    input_video_path = run_dir / f"sequence_input_{run_name}.mp4"
    required_outputs = [
        run_dir / "Professional_Analysis_H264.mp4",
        run_dir / "tracking_points_stable.csv",
        run_dir / "track_summary_stable.csv",
        run_dir / "path_history_stable.csv",
        run_dir / "vehicle_count_stable.csv",
        run_dir / "class_voting.csv",
        run_dir / "analysis.json",
    ]

    if not all(path.exists() and path.stat().st_size > 0 for path in required_outputs):
        progress = st.progress(0, text="Preparing image sequence...")
        status = st.empty()

        first_frame = cv2.imdecode(
            np.frombuffer(image_files[0].getvalue(), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if first_frame is None:
            raise ValueError(f"Could not read image: {image_files[0].name}")

        height, width = first_frame.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("The first image has invalid dimensions.")

        writer = cv2.VideoWriter(
            str(input_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            25.0,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("Could not create a video from the selected image sequence.")

        try:
            for index, uploaded_image in enumerate(image_files):
                frame = cv2.imdecode(
                    np.frombuffer(uploaded_image.getvalue(), dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if frame is None:
                    raise ValueError(f"Could not read image: {uploaded_image.name}")

                # Keep a consistent frame size for VideoWriter and YOLO.
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(
                        frame, (width, height), interpolation=cv2.INTER_AREA
                    )
                writer.write(frame)
                progress.progress(
                    (index + 1) / len(image_files),
                    text=f"Preparing frames: {index + 1:,}/{len(image_files):,}",
                )
        finally:
            writer.release()

        if not input_video_path.exists() or input_video_path.stat().st_size == 0:
            raise RuntimeError("The temporary sequence video could not be created.")

        status.info("Running YOLO11s detection and BoT-SORT tracking...")
        analyze_uploaded_video(input_video_path, run_dir, progress, status)
        progress.progress(1.0, text="Sequence analysis completed.")
        status.success("Image sequence analyzed and saved successfully.")

        # Preserve the original sequence information for the saved-sequence list.
        metadata_path = run_dir / "analysis.json"
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)
            metadata["source_video"] = f"{run_name} ({len(image_files)} images)"
            metadata["source_type"] = "image_sequence"
            metadata["source_images"] = len(image_files)
            with open(metadata_path, "w", encoding="utf-8") as metadata_file:
                json.dump(metadata, metadata_file, indent=4)

    return {
        "video": run_dir / "Professional_Analysis_H264.mp4",
        "result_dir": run_dir,
        "source_name": f"{run_name} ({len(image_files)} images)",
        "digest": digest,
    }



# ==========================================
# LIGHT UI
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
    --ink: #14213D;
    --ink-soft: #5B6B82;
    --paper: #F4F6F8;
    --surface: #FFFFFF;
    --line: #DDE3EA;
    --accent: #0B6E99;
    --accent-dark: #095A7E;
    --accent-tint: #E6F2F7;
    --free: #1F9D55;
    --moderate: #E8A317;
    --heavy: #D64545;
}

html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif;
}

.stApp {
    background: var(--paper);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: rgba(244, 246, 248, 0.92);
}

[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--line);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1, h2, h3, h4, h5 {
    color: var(--ink);
    letter-spacing: -0.01em;
}

/* ---------- Hero ---------- */

.hero {
    position: relative;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 32px 36px 28px 36px;
    margin-bottom: 28px;
    overflow: hidden;
    box-shadow: 0 1px 2px rgba(20, 33, 61, 0.04),
                0 8px 24px rgba(20, 33, 61, 0.05);
}

.hero::before {
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 6px;
    background: linear-gradient(
        to bottom,
        var(--heavy) 0 33.3%,
        var(--moderate) 33.3% 66.6%,
        var(--free) 66.6% 100%
    );
}

.hero-title {
    font-size: 32px;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.2;
    margin-bottom: 8px;
}

.hero-subtitle {
    color: var(--ink-soft);
    font-size: 15.5px;
    max-width: 62ch;
    line-height: 1.55;
    margin-bottom: 22px;
}

.legend {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: var(--paper);
    font-size: 13px;
    font-weight: 500;
    color: var(--ink);
}

.dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
}

.dot.free { background: var(--free); }
.dot.moderate { background: var(--moderate); }
.dot.heavy { background: var(--heavy); }

/* ---------- Sections ---------- */

.section-heading {
    color: var(--ink);
    font-size: 20px;
    font-weight: 650;
    margin: 26px 0 14px 0;
}

.section-note {
    color: var(--ink-soft);
    font-size: 14px;
    margin: -8px 0 16px 0;
}

/* ---------- Pipeline cards ---------- */

.feature-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 22px 22px 20px 22px;
    min-height: 150px;
    box-shadow: 0 1px 2px rgba(20, 33, 61, 0.04);
}

.feature-icon {
    width: 42px;
    height: 42px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--accent-tint);
    border-radius: 10px;
    font-size: 21px;
    margin-bottom: 14px;
}

.feature-title {
    color: var(--ink);
    font-size: 17px;
    font-weight: 650;
    margin-bottom: 5px;
}

.feature-description {
    color: var(--ink-soft);
    font-size: 13.5px;
    line-height: 1.5;
}

/* ---------- Containers with border ---------- */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border-color: var(--line) !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(20, 33, 61, 0.04);
}

/* ---------- Metrics ---------- */

div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px;
}

div[data-testid="stMetricLabel"] { color: var(--ink-soft); }
div[data-testid="stMetricValue"] { color: var(--ink); }

/* ---------- Buttons ---------- */

.stButton > button {
    background: var(--accent);
    color: #FFFFFF;
    border: 1px solid var(--accent);
    border-radius: 9px;
    min-height: 44px;
    font-weight: 600;
    font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif;
    transition: background 0.15s ease, box-shadow 0.15s ease;
}

.stButton > button:hover {
    background: var(--accent-dark);
    border-color: var(--accent-dark);
    color: #FFFFFF;
    box-shadow: 0 4px 12px rgba(11, 110, 153, 0.25);
}

.stButton > button:focus-visible {
    outline: 3px solid rgba(11, 110, 153, 0.35);
    outline-offset: 2px;
}

/* ---------- Uploader ---------- */

[data-testid="stFileUploader"] section {
    background: var(--surface);
    border: 1.5px dashed #B6C2D1;
    border-radius: 12px;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--accent);
    background: var(--accent-tint);
}

/* ---------- Sidebar ---------- */

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 2px;
}

.brand-mark {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background: var(--ink);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
}

.brand-name {
    font-size: 17px;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.1;
}

.brand-tag {
    font-size: 12.5px;
    color: var(--ink-soft);
    margin: 4px 0 0 46px;
}

.spec-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid var(--line);
    font-size: 13.5px;
}

.spec-row span:first-child { color: var(--ink-soft); }
.spec-row span:last-child { color: var(--ink); font-weight: 600; }

hr { border-color: var(--line); }

footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-mark">🚦</div>
        <div class="brand-name">Traffic Intelligence</div>
    </div>
    <div class="brand-tag">AI-powered traffic monitoring</div>
    """, unsafe_allow_html=True)

    st.divider()

    st.radio(
        "Navigation",
        PAGES,
        key="page"
    )

    st.divider()

    st.markdown("""
    <div class="spec-row"><span>Detection</span><span>YOLO11s</span></div>
    <div class="spec-row"><span>Tracking</span><span>BoT-SORT</span></div>
    <div class="spec-row"><span>Dataset</span><span>VisDrone2019</span></div>
    """, unsafe_allow_html=True)

page = st.session_state.page

# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-title">AI-Based Vehicle Traffic Analysis</div>
    <div class="hero-subtitle">
        Detect and track vehicles in drone footage, then see how
        congested the road is.
    </div>
    <div class="legend">
        <span class="pill"><span class="dot free"></span>Free flow</span>
        <span class="pill"><span class="dot moderate"></span>Moderate</span>
        <span class="pill"><span class="dot heavy"></span>Congested</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-heading">How it works</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🎯</div>
            <div class="feature-title">Vehicle detection</div>
            <div class="feature-description">
                YOLO11s detects vehicles in every video frame.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🔍</div>
            <div class="feature-title">Object tracking</div>
            <div class="feature-description">
                BoT-SORT assigns IDs to follow vehicles across frames.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🚦</div>
            <div class="feature-title">Congestion monitoring</div>
            <div class="feature-description">
                Frame-level vehicle counts indicate traffic conditions.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Analysis overview</div>',
        unsafe_allow_html=True
    )

    try:
        dashboard_data, missing_files = load_dashboard_data()

        if missing_files:
            st.warning(
                "Some result files are missing from the outputs folder: "
                + ", ".join(missing_files)
            )
        else:
            tracks_data = dashboard_data["tracks"]
            counts_data = dashboard_data["counts"]

            total_tracks = int(tracks_data["track_id"].nunique())
            total_detections = int(len(dashboard_data["tracking"]))
            total_frames = int(len(counts_data))
            average_vehicles = float(counts_data["vehicle_count"].mean())
            maximum_vehicles = int(counts_data["vehicle_count"].max())
            minimum_vehicles = int(counts_data["vehicle_count"].min())

            metric_row_1 = st.columns(3, gap="medium")
            metric_row_1[0].metric("Total Tracks", f"{total_tracks:,}")
            metric_row_1[1].metric("Total Detections", f"{total_detections:,}")
            metric_row_1[2].metric("Total Frames", f"{total_frames:,}")

            metric_row_2 = st.columns(3, gap="medium")
            metric_row_2[0].metric("Average Vehicles / Frame", f"{average_vehicles:.2f}")
            metric_row_2[1].metric("Maximum Vehicles", f"{maximum_vehicles}")
            metric_row_2[2].metric("Minimum Vehicles", f"{minimum_vehicles}")

            st.markdown(
                '<div class="section-heading">Traffic and vehicle insights</div>',
                unsafe_allow_html=True
            )

            chart_col_1, chart_col_2 = st.columns(2, gap="large")

            with chart_col_1:
                with st.container(border=True):
                    st.markdown("#### Congestion distribution")
                    congestion = (
                        counts_data["congestion_level"]
                        .value_counts()
                        .reindex(["Low", "Medium", "High"], fill_value=0)
                    )
                    st.bar_chart(congestion, horizontal=True)
                    st.caption(
                        "Number of frames in each congestion level."
                    )

            with chart_col_2:
                with st.container(border=True):
                    st.markdown("#### Vehicle class distribution")
                    class_distribution = (
                        tracks_data["stable_class"]
                        .value_counts()
                        .sort_values(ascending=False)
                    )
                    st.bar_chart(class_distribution, horizontal=True)
                    st.caption("Number of unique tracked vehicles by stable class.")

            with st.container(border=True):
                st.markdown("#### Vehicles per frame")
                frame_counts = (
                    counts_data[["frame", "vehicle_count"]]
                    .sort_values("frame")
                    .set_index("frame")
                )
                st.line_chart(frame_counts)
                st.caption("Vehicle count for each frame in the analyzed sequence.")

            st.markdown(
                '<div class="section-heading">Track duration</div>',
                unsafe_allow_html=True
            )
            duration_col_1, duration_col_2, duration_col_3 = st.columns(3, gap="medium")
            durations = tracks_data["track_duration_sec"]
            duration_col_1.metric("Average Track Duration", f"{durations.mean():.2f} s")
            duration_col_2.metric("Median Track Duration", f"{durations.median():.2f} s")
            duration_col_3.metric("Longest Track Duration", f"{durations.max():.2f} s")

    except Exception as error:
        st.error(f"Could not load dashboard data: {error}")

    st.markdown(
        '<div class="section-heading">Start analysis</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown("### Existing sequence or video")
            st.write(
                "Watch the analyzed drone sequence with detections "
                "and tracks drawn on it."
            )
            st.button(
                "Open results",
                key="existing_btn",
                use_container_width=True,
                on_click=go_to,
                args=("Existing sequence or video",)
            )

    with col2:
        with st.container(border=True):
            st.markdown("### Upload new video")
            st.write(
                "Add a traffic video to run through the detection "
                "and tracking pipeline."
            )
            st.button(
                "Upload video",
                key="upload_btn",
                use_container_width=True,
                on_click=go_to,
                args=("Upload New Video",)
            )

# ==========================================
# EXISTING SEQUENCE
# ==========================================

elif page == "Existing sequence or video":

    st.markdown(
        '<div class="section-heading">Existing sequence or video</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-note">Select a saved sequence or upload a new one. '
        'New uploads are analyzed automatically and saved separately.</div>',
        unsafe_allow_html=True
    )

    # Uploading here is intentionally separate from the unchanged Upload New Video page.
    # Select the complete image sequence folder in one operation.
    uploaded_sequence_images = st.file_uploader(
        "Upload Sequence Folder",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
        accept_multiple_files="directory",
        key="existing_sequence_folder_uploader",
        help="Select the complete sequence folder. Images are sorted by filename and analyzed with YOLO11s + BoT-SORT."
    )

    if uploaded_sequence_images:
        digest_builder = hashlib.sha256()
        for image_file in sorted(
            uploaded_sequence_images,
            key=lambda file: natural_sort_key(file.name),
        ):
            digest_builder.update(image_file.name.encode("utf-8", errors="ignore"))
            digest_builder.update(image_file.getvalue())
        uploaded_digest = digest_builder.hexdigest()
        processed_digest = st.session_state.get("processed_sequence_digest")

        st.caption(f"Selected images: {len(uploaded_sequence_images):,}")
        if processed_digest != uploaded_digest:
            try:
                with st.spinner("Analyzing the image sequence. This may take a while..."):
                    processed = process_uploaded_image_sequence(uploaded_sequence_images)
                st.session_state["processed_sequence_digest"] = uploaded_digest
                st.session_state["selected_sequence_label"] = (
                    f'{processed["source_name"]} — {processed["result_dir"].name}'
                )
                st.success("Image sequence has been analyzed and added to saved sequences.")
            except Exception as error:
                st.error(f"Sequence analysis failed: {error}")
                st.exception(error)

    saved_sequences = discover_saved_sequences()

    if saved_sequences:
        labels = list(saved_sequences.keys())
        preferred_label = st.session_state.get("selected_sequence_label")
        if preferred_label in labels:
            st.session_state["saved_sequence_selector"] = preferred_label
        elif st.session_state.get("saved_sequence_selector") not in labels:
            st.session_state["saved_sequence_selector"] = labels[0]

        selected_label = st.selectbox(
            "Choose a sequence or video",
            options=labels,
            key="saved_sequence_selector"
        )
        selected_sequence = saved_sequences[selected_label]
        selected_video = selected_sequence["video"]
        selected_result_dir = selected_sequence["result_dir"]

        # Show the analyzed video first, using the full available page width.
        st.video(str(selected_video))

        # Sequence details are displayed directly below the video.
        with st.container(border=True):
            st.markdown("#### Sequence or video details")
            detail_cols = st.columns(4, gap="medium")
            detail_cols[0].markdown(
                f'**Sequence or video**\n\n{selected_sequence["source_name"]}'
            )
            detail_cols[1].markdown("**Detector**\n\nYOLO11s")
            detail_cols[2].markdown("**Tracker**\n\nBoT-SORT")
            detail_cols[3].markdown("**Classification**\n\nMajority Voting")

        # Metrics and charts now span the full page width below the video.
        try:
            sequence_data, missing_files = load_sequence_metrics(selected_result_dir)
            if missing_files:
                st.warning(
                    "Metrics are unavailable. Missing files: " + ", ".join(missing_files)
                )
            else:
                sequence_tracks = sequence_data["tracks"]
                sequence_counts = sequence_data["counts"]
                sequence_points = sequence_data["tracking"]

                st.markdown(
                    '<div class="section-heading">Sequence or video metrics</div>',
                    unsafe_allow_html=True
                )
                metric_cols = st.columns(5, gap="medium")
                metric_cols[0].metric(
                    "Tracked Vehicles",
                    f'{sequence_tracks["track_id"].nunique():,}'
                )
                metric_cols[1].metric("Total Detections", f"{len(sequence_points):,}")
                metric_cols[2].metric("Frames Analyzed", f"{len(sequence_counts):,}")
                metric_cols[3].metric(
                    "Average Vehicles / Frame",
                    f'{sequence_counts["vehicle_count"].mean():.2f}'
                )
                metric_cols[4].metric(
                    "Average Dwell Time",
                    f'{sequence_tracks["track_duration_sec"].mean():.2f} s'
                )

                chart_cols = st.columns(2, gap="large")
                with chart_cols[0]:
                    with st.container(border=True):
                        st.markdown("#### Traffic level distribution")
                        traffic_distribution = (
                            sequence_counts["congestion_level"]
                            .value_counts()
                            .reindex(["Low", "Medium", "High"], fill_value=0)
                        )
                        st.bar_chart(traffic_distribution, horizontal=True)

                with chart_cols[1]:
                    with st.container(border=True):
                        st.markdown("#### Vehicle count per frame")
                        frame_counts = (
                            sequence_counts[["frame", "vehicle_count"]]
                            .sort_values("frame")
                            .set_index("frame")
                        )
                        st.line_chart(frame_counts)

        except Exception as error:
            st.warning(f"Sequence or video metrics are unavailable: {error}")

        st.caption(f"Saved results: {selected_result_dir}")

    else:
        st.info(
            "No saved sequence was found. Upload a folder of images above to create the first analyzed sequence."
        )

    st.button(
        "Back to dashboard",
        key="back_btn",
        use_container_width=True,
        on_click=go_to,
        args=("Dashboard",)
    )

# ==========================================
# UPLOAD NEW VIDEO
# ==========================================

elif page == "Upload New Video":

    st.markdown(
        '<div class="section-heading">New video analysis</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-note">Supported formats: MP4, AVI, MOV, MKV</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv"],
        key="new_video_uploader"
    )

    if uploaded_file is not None:
        st.success(f"Uploaded: {uploaded_file.name}")
        st.video(uploaded_file)

        if st.button(
            "Run vehicle analysis",
            key="run_new_video_analysis",
            use_container_width=True,
            type="primary",
        ):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            run_name = safe_filename(uploaded_file.name)
            run_dir = OUTPUT_DIR / f"{run_name}_analysis"
            run_dir.mkdir(parents=True, exist_ok=True)
            input_video_path = run_dir / f"input_{run_name}{Path(uploaded_file.name).suffix.lower()}"

            with open(input_video_path, "wb") as file:
                file.write(uploaded_file.getbuffer())

            progress = st.progress(0, text="Preparing video...")
            status = st.empty()

            try:
                status.info("Loading YOLO11s and starting BoT-SORT tracking...")
                result = analyze_uploaded_video(
                    input_video_path,
                    run_dir,
                    progress,
                    status,
                )
                st.session_state["latest_video_analysis"] = {
                    "run_dir": str(run_dir),
                    "video_path": str(result["video"]),
                    "source_name": uploaded_file.name,
                }
                progress.progress(1.0, text="Analysis completed.")
                status.success("Video analysis completed successfully.")

            except Exception as error:
                status.error(f"Analysis failed: {error}")
                st.exception(error)

    latest = st.session_state.get("latest_video_analysis")
    if latest and Path(latest["video_path"]).exists():
        result_video = Path(latest["video_path"])
        result_dir = Path(latest["run_dir"])

        st.markdown(
            '<div class="section-heading">Analysis results</div>',
            unsafe_allow_html=True
        )
        st.video(str(result_video))

        try:
            result_tracks = pd.read_csv(result_dir / "track_summary_stable.csv")
            result_counts = pd.read_csv(result_dir / "vehicle_count_stable.csv")
            result_points = pd.read_csv(result_dir / "tracking_points_stable.csv")

            k1, k2, k3 = st.columns(3, gap="medium")
            k1.metric("Tracked Vehicles", f"{result_tracks['track_id'].nunique():,}")
            k2.metric("Total Detections", f"{len(result_points):,}")
            k3.metric("Frames Analyzed", f"{len(result_counts):,}")

            k4, k5, k6 = st.columns(3, gap="medium")
            k4.metric(
                "Average Vehicles / Frame",
                f"{result_counts['vehicle_count'].mean():.2f}"
            )
            k5.metric("Maximum Vehicles", f"{result_counts['vehicle_count'].max():,}")
            k6.metric(
                "Average Track Duration",
                f"{result_tracks['track_duration_sec'].mean():.2f} s"
            )

            chart_left, chart_right = st.columns(2, gap="large")
            with chart_left:
                with st.container(border=True):
                    st.markdown("#### Congestion distribution")
                    congestion = (
                        result_counts["congestion_level"]
                        .value_counts()
                        .reindex(["Low", "Medium", "High"], fill_value=0)
                    )
                    st.bar_chart(congestion, horizontal=True)

            with chart_right:
                with st.container(border=True):
                    st.markdown("#### Vehicle class distribution")
                    class_distribution = (
                        result_tracks["stable_class"]
                        .value_counts()
                        .sort_values(ascending=False)
                    )
                    st.bar_chart(class_distribution, horizontal=True)

            with st.container(border=True):
                st.markdown("#### Vehicles per frame")
                frame_counts = (
                    result_counts[["frame", "vehicle_count"]]
                    .sort_values("frame")
                    .set_index("frame")
                )
                st.line_chart(frame_counts)

            st.caption(f"Results saved in: {result_dir}")
            for csv_name in [
                "tracking_points_stable.csv",
                "track_summary_stable.csv",
                "path_history_stable.csv",
                "vehicle_count_stable.csv",
                "class_voting.csv",
            ]:
                csv_path = result_dir / csv_name
                if csv_path.exists():
                    st.download_button(
                        f"Download {csv_name}",
                        data=csv_path.read_bytes(),
                        file_name=csv_name,
                        mime="text/csv",
                        key=f"download_{csv_name}",
                    )
        except Exception as error:
            st.warning(f"Could not load the new analysis summaries: {error}")

