import streamlit as st
import pandas as pd
import altair as alt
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


def find_dashboard_dir():
    """Use outputs/ if complete, otherwise the newest complete saved analysis."""
    candidates = list(OUTPUT_DIR.glob("*_analysis")) + list(OUTPUT_DIR.glob("sequences/*"))
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for folder in [OUTPUT_DIR] + candidates:
        if all((folder / path.name).exists() for path in CSV_PATHS.values()):
            return folder
    return None


def load_dashboard_data():
    folder = find_dashboard_dir()
    if folder is None:
        return None, list(CSV_PATHS)

    data = {
        name: pd.read_csv(folder / path.name)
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

PAGES = ["Dashboard", "Existing sequence or video", "Upload New Video", "Upload Sequence Folder"]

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


@st.cache_resource(show_spinner=False)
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


def hide_old_content():
    """Stop faded elements of the previous run from leaving a long empty scroll."""
    st.markdown(
        '<style>[data-stale="true"], [data-testid="stMain"] [class*="st-key-card_"] '
        '{ display:none !important; }</style>',
        unsafe_allow_html=True,
    )


def remove_file(path):
    """Delete a temporary video; a locked file must not fail the analysis."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def track_video(model, class_names, video_path, progress_bar, status_box):
    """First pass: detect and track the vehicles in every frame."""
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

    return records, frame_detection_map, class_votes, track_frames, track_centers, frame_index, fps, width, height


def build_tables(records, frame_detection_map, class_votes, track_frames, track_centers,
                 frame_index, fps, run_dir):
    """Majority voting, feature extraction and CSV export."""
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

    return stable_classes, dwell_times, tracking_df, tracks_df, paths_df, counts_df, voting_df


def render_video(video_path, run_dir, frame_detection_map, stable_classes, counts_df,
                 dwell_times, frame_index, fps, width, height, progress_bar):
    """Second pass: draw the annotated MP4V video."""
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
                trails=trails if st.session_state.get("show_trails", True) else {},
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

    return output_video


def convert_to_h264(run_dir, output_video):
    """Convert the MP4V video to browser-friendly H.264."""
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

    remove_file(output_video)  # the MP4V copy is only an intermediate
    output_video = h264_video

    return output_video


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

    (records, frame_detection_map, class_votes, track_frames, track_centers, frame_index, fps, width, height) = track_video(
        model, class_names, video_path, progress_bar, status_box)
    (stable_classes, dwell_times, tracking_df, tracks_df, paths_df, counts_df, voting_df) = build_tables(
        records, frame_detection_map, class_votes, track_frames, track_centers,
        frame_index, fps, run_dir)
    output_video = render_video(
        video_path, run_dir, frame_detection_map, stable_classes, counts_df,
        dwell_times, frame_index, fps, width, height, progress_bar)
    output_video = convert_to_h264(run_dir, output_video)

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
        try:
            analyze_uploaded_video(input_video_path, run_dir, progress, status)
        finally:
            remove_file(input_video_path)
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
# THEMED UI (Light / Dark)
# ==========================================

# A plain session key (not tied to a widget) keeps the choice across pages.
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False


def toggle_theme():
    st.session_state.dark_mode = not st.session_state.dark_mode


THEMES = {
    False: {"ink": "#111533", "soft": "#5A6285", "paper": "#F4F6FD", "surface": "#FFFFFF",
            "line": "#DFE3F4", "accent": "#4F46E5", "accent2": "#0891B2",
            "on-accent": "#FFFFFF", "tint": "#ECEBFF", "side": "#FFFFFF", "scheme": "light"},
    True: {"ink": "#EDF1FF", "soft": "#A3AFD6", "paper": "#0F162E", "surface": "#19223F",
           "line": "#2F3C6B", "accent": "#8B93FF", "accent2": "#2DD4EF",
           "on-accent": "#0B1024", "tint": "#242E5C", "side": "#141C37", "scheme": "dark"},
}
theme = THEMES[st.session_state.dark_mode]

theme_vars = ":root{" + "".join(
    f"--{name}:{value};" for name, value in theme.items() if name != "scheme"
) + f"color-scheme:{theme['scheme']};}}"

st.markdown("<style>" + theme_vars + """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

/* ---------- 1. Base and typography ---------- */
html, body, .stApp, button, input { font-family:'IBM Plex Sans','Segoe UI',sans-serif; }
.stApp { color:var(--ink); background:
    radial-gradient(900px 500px at 90% -5%, color-mix(in srgb,var(--accent) 16%,transparent), transparent 70%),
    radial-gradient(700px 500px at 15% 105%, color-mix(in srgb,var(--accent2) 11%,transparent), transparent 70%),
    var(--paper); }
h1, h2, h3, h4, h5, .stApp p, .stApp li, .stApp label, [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] :is(div,p,span,strong,li,h1,h2,h3,h4,h5),
.stApp [data-testid="stHeading"] * { color:var(--ink); }
h1, h2, h3, h4, .hero-title, .section-heading, .feature-title, .brand-name,
[data-testid="stMetricValue"] * { font-family:'Space Grotesk','IBM Plex Sans',sans-serif !important; }
[data-testid="stCaptionContainer"] p { color:var(--soft); }
.stApp :is(.hero-subtitle,.section-note,.feature-description,.brand-tag,.start-text),
.stApp .spec-row span:first-child { color:var(--soft) !important; }
hr { border-color:var(--line); }
footer { visibility:hidden; }

/* ---------- 2. Layout and top bar ---------- */
.block-container { padding-top:3.5rem; }
.block-container, [data-testid="stMainBlockContainer"] {
    max-width:1180px !important; margin-left:0 !important; margin-right:auto !important;
    padding-left:1.75rem !important; padding-right:1.75rem !important; padding-bottom:5rem !important; }
@media (min-width:768px) {
    .block-container, [data-testid="stMainBlockContainer"] {
        max-width:1396px !important; margin-left:auto !important;
        padding-left:3rem !important; padding-right:3rem !important; }
}
[data-testid="stHeader"] { background:color-mix(in srgb,var(--paper) 92%,transparent);
    border-bottom:1px solid var(--line); }
[data-testid="stHeader"] * { color:var(--ink); }
.st-key-theme_toggle { position:fixed; top:.65rem; right:15rem; z-index:1000001; width:auto !important; }

/* ---------- 3. Sidebar ---------- */
[data-testid="stSidebar"] { background:var(--side); border-right:1px solid var(--line); }
[data-testid="stSidebar"] [role="radiogroup"] { gap:8px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    width:100%; margin:0; padding:10px 12px; border:1px solid var(--line); border-radius:14px; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:var(--tint); border-color:var(--accent); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background:linear-gradient(95deg,var(--tint),transparent); border-color:var(--accent);
    box-shadow:0 0 18px -7px var(--accent); }
/* hide the radio circles */
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-of-type:not(:has([data-testid="stMarkdownContainer"])),
[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])) { display:none; }
[data-testid="stSidebar"] hr { display:block; height:0; margin:18px 0; opacity:1; background:none !important;
    border:0 !important; border-top:1px solid var(--line) !important; }
.brand { display:flex; align-items:center; gap:10px; }
.brand-mark { font-size:20px; padding:4px 7px; border-radius:9px; background:var(--tint); }
.brand-name { font-size:17px; font-weight:700; }
.brand-tag { font-size:12.5px; margin-top:6px; }
.spec-card { border:1px solid var(--line); border-radius:16px; padding:4px 14px; background:var(--surface); }
.spec-row { display:flex; justify-content:space-between; padding:8px 0;
    border-bottom:1px solid var(--line); font-size:13.5px; }
.spec-row span:last-child { color:var(--accent); font-weight:600; }
.spec-card .spec-row:last-child { border-bottom:0; }

/* ---------- 4. Page header ---------- */
.hero { position:relative; overflow:hidden; margin-bottom:24px; padding:40px 36px; border-radius:24px;
    border:1px solid var(--line); background:linear-gradient(125deg,var(--surface) 35%,var(--tint)); }
.hero::before { content:""; position:absolute; left:0; top:0; bottom:0; width:6px;
    background:linear-gradient(to bottom,#D64545 0 33.3%,#E8A317 33.3% 66.6%,#1F9D55 66.6% 100%); }
.hero-title { margin-bottom:6px; font-size:clamp(28px,3.6vw,44px); font-weight:700; line-height:1.15;
    letter-spacing:-.03em; background:linear-gradient(90deg,var(--ink) 30%,var(--accent),var(--accent2));
    -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; }
.hero-subtitle { margin-bottom:18px; }
.legend { display:flex; flex-wrap:wrap; gap:18px; font-size:13px; }
.pill { display:inline-flex; align-items:center; gap:7px; padding:5px 13px;
    border:1px solid var(--line); border-radius:99px; background:var(--surface); }
.dot { width:10px; height:10px; border-radius:50%; }
.dot.free { background:#1F9D55; }
.dot.moderate { background:#E8A317; }
.dot.heavy { background:#D64545; }

/* ---------- 5. Sections, cards and metrics ---------- */
.section-heading { font-size:21px; font-weight:650; margin:26px 0 12px; }
.section-note { font-size:14px; margin:-6px 0 16px; }
.feature-card, [class*="st-key-card_"], [data-testid="stMetric"] {
    border:1px solid var(--line) !important; border-radius:20px;
    background:color-mix(in srgb,var(--surface) 88%,transparent);
    box-shadow:0 14px 36px -24px color-mix(in srgb,var(--accent) 65%,transparent); }
.feature-card:hover, [data-testid="stMetric"]:hover { border-color:var(--accent) !important; }
.feature-card { padding:22px; min-height:200px; }
.feature-icon { display:grid; place-items:center; width:42px; height:42px; margin-bottom:12px; font-size:22px;
    border:1px solid var(--line); border-radius:14px; background:var(--tint); }
.feature-title { font-size:17px; font-weight:650; margin-bottom:5px; }
.feature-description { font-size:13.5px; }
.start-title { font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; line-height:1.3; min-height:60px; }
.start-text { font-size:14.5px; line-height:1.6; min-height:72px; }
[data-testid="stMetric"] { padding:16px; }
[data-testid="stMetricLabel"] * { color:var(--soft) !important; }
[data-testid="stMetricValue"] * { color:var(--accent) !important; }
.st-key-card_trails { margin-top:14px; border-radius:16px; }
[data-testid="stColumn"] [class*="st-key-card_"] + div,
[data-testid="stColumn"] [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"] { margin-top:12px; }

/* ---------- 6. Buttons ---------- */
.stButton button, .stDownloadButton button { min-height:44px; height:100%; font-weight:600;
    color:var(--accent); background:var(--surface); border:1px solid var(--line); border-radius:12px; }
.stButton button:hover, .stDownloadButton button:hover {
    color:var(--accent); background:var(--tint); border-color:var(--accent); }
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {
    border:0; color:var(--on-accent); background:linear-gradient(95deg,var(--accent),var(--accent2)); }
.stDownloadButton button { gap:6px; font-weight:500; color:var(--ink); border-radius:10px; }
.stDownloadButton button:hover { color:var(--ink); }
.stDownloadButton [data-testid="stIconMaterial"] { color:var(--accent); font-size:18px; }
.stApp button p, .stApp button [data-testid="stMarkdownContainer"],
.stApp button [data-testid="stMarkdownContainer"] * { color:inherit !important; }
.stApp button:focus-visible { outline:3px solid var(--accent); outline-offset:2px; }
.stApp .st-key-theme_toggle button { display:flex; align-items:center; justify-content:center;
    width:38px; height:38px; min-height:38px; padding:0 !important; line-height:1;
    background:var(--surface) !important; border:1px solid var(--line) !important; border-radius:50% !important; }
.stApp .st-key-theme_toggle button:hover { border-color:var(--accent) !important; }
.st-key-theme_toggle button :is(div,p,span) { display:flex; align-items:center; justify-content:center;
    margin:0 !important; padding:0 !important; line-height:1 !important; }

/* ---------- 7. File uploader ---------- */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {
    background:var(--surface); border:1.5px dashed var(--line); border-radius:12px; }
[data-testid="stFileUploader"] section * { color:var(--ink); }
[data-testid="stFileUploader"] button { background:var(--tint); border-color:var(--line); }
[data-testid="stFileUploader"] small, [data-testid="stFileUploaderFile"] * { color:var(--soft); }
/* keep the long file list clipped inside its box */
[data-testid="stFileChips"] { position:relative; }
/* readable file names in both themes */
[data-testid="stFileChip"] { background:var(--tint) !important; border-color:var(--line) !important; }
[data-testid="stFileChip"] small { color:var(--soft) !important; }
[data-testid="stFileChip"] > div:first-child { background:var(--surface) !important; border:1px solid var(--line); }
[data-testid="stFileChip"] > div:first-child svg { color:var(--accent) !important; }
[data-testid="stFileChip"] button { background:transparent !important; border:0; }
[data-testid="stTooltipIcon"] button { background:transparent !important; border:0; }
[data-testid="stTooltipIcon"] svg { color:var(--soft) !important; stroke:var(--soft) !important; }

/* ---------- 8. Menus and messages ---------- */
[data-baseweb="select"] > div, [data-baseweb="popover"] > div, [role="listbox"], [role="option"] {
    background:var(--surface) !important; color:var(--ink) !important; border-color:var(--line) !important; }
[data-baseweb="select"] * { color:var(--ink); }
[data-testid="stSelectbox"] [role="group"] {
    background:var(--surface) !important; border-color:var(--line) !important; }
[data-testid="stSelectbox"] :is(input,button,svg) {
    background:transparent !important; color:var(--ink) !important; -webkit-text-fill-color:var(--ink); }
[data-testid="stSelectbox"] input::placeholder { color:var(--soft); -webkit-text-fill-color:var(--soft); }
[data-testid="stTooltipContent"], [role="tooltip"] {
    background:var(--surface) !important; color:var(--ink) !important; }
[data-testid="stTooltipContent"] *, [role="tooltip"] * { background:transparent !important; color:var(--ink) !important; }
[data-testid="stElementToolbar"] *:not(svg):not(path) { background-color:var(--surface) !important; }
[data-testid="stElementToolbar"] svg { color:var(--ink) !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background:var(--tint) !important; }
[data-testid="stAlertContainer"] { background:var(--tint); border:1px solid var(--line); }
[data-testid="stAlertContainer"] *, [data-testid="stSpinner"] * { color:var(--ink); }
[data-testid="stException"] pre, [data-testid="stException"] code { background:var(--surface); color:var(--ink); }

""" + ("""
/* Data tables are drawn on a canvas, so dark mode flips and tints their pixels */
[data-testid="stDataFrame"] { background:var(--surface); isolation:isolate; border-radius:10px; }
[data-testid="stDataFrame"] > div { filter:invert(1) hue-rotate(180deg); mix-blend-mode:screen; }
[data-testid="stDataFrame"] [data-testid="stElementToolbar"] *:not(svg):not(path) {
    background-color:#C9D3F8 !important; }
[data-testid="stDataFrame"] [data-testid="stElementToolbar"] svg { color:#111111 !important; }
""" if st.session_state.dark_mode else "") + """
</style>""", unsafe_allow_html=True)


_card_ids = iter(range(10_000))


def card():
    """Bordered container with a stable class for theming."""
    return st.container(border=True, key=f"card_{next(_card_ids)}")


def insight_charts(counts, tracks):
    """Distributions stacked on the left, vehicle count per frame on the right."""
    left, right = st.columns(2, gap="large")
    with left:
        with card():
            st.markdown("#### Traffic level distribution")
            levels = (counts["congestion_level"].value_counts()
                      .reindex(["Low", "Medium", "High"], fill_value=0))
            themed_chart(levels, horizontal=True, height=170)
        with card():
            st.markdown("#### Vehicle class distribution")
            themed_chart(tracks["stable_class"].value_counts(), horizontal=True, height=170)
    with right:
        with card():
            st.markdown("#### Vehicle count per frame")
            per_frame = counts[["frame", "vehicle_count"]].sort_values("frame").set_index("frame")
            themed_chart(per_frame, height=455)


CSV_LABELS = [
    ("Tracking Points", "tracking"),
    ("Track Summary", "tracks"),
    ("Path History", "paths"),
    ("Vehicle Counts", "counts"),
    ("Class Voting", "voting"),
]


def csv_download_buttons(result_dir, key_prefix):
    """One download button for every CSV file that exists in result_dir."""
    files = [(label, result_dir / CSV_PATHS[name].name)
             for label, name in CSV_LABELS]
    files = [(label, path) for label, path in files if path.exists()]
    if not files:
        return
    for column, (label, path) in zip(st.columns(len(files), gap="small"), files):
        with column:
            st.download_button(
                label,
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                icon=":material/download:",
                key=f"{key_prefix}_{result_dir.name}_{path.name}",
                width="stretch",
            )


def vehicle_search(result_dir):
    """Look up one Track ID and show its class, duration and path."""
    st.markdown('<div class="section-heading">Vehicle search</div>', unsafe_allow_html=True)
    try:
        tracks = pd.read_csv(result_dir / "track_summary_stable.csv")
        points = pd.read_csv(result_dir / "tracking_points_stable.csv")
        track_id = st.selectbox(
            "Track ID",
            sorted(tracks["track_id"].unique().tolist()),
            index=None,
            placeholder="Type or choose a Track ID",
            key=f"search_{result_dir.name}",
        )
        if track_id is None:
            return

        vehicle = tracks[tracks["track_id"] == track_id].iloc[0]
        path = points[points["track_id"] == track_id].sort_values("frame")
        cols = st.columns(3)
        cols[0].metric("Class", str(vehicle["stable_class"]).title())
        cols[1].metric("Duration", f'{vehicle["track_duration_sec"]:.2f} s')
        cols[2].metric("Frames", f'{path["frame"].min()} - {path["frame"].max()}')

        xy = next(
            (pair for pair in [("x", "y"), ("x_center", "y_center"), ("cx", "cy")]
             if set(pair).issubset(path.columns)),
            None,
        )
        if xy is None:
            st.info("This result has no position columns, so the path cannot be drawn.")
            return

        data = path[["frame", *xy]].copy()
        data.columns = ["frame", "x", "y"]
        base = alt.Chart(data).encode(
            x=alt.X("x:Q", title="X", scale=alt.Scale(zero=False)),
            y=alt.Y("y:Q", title="Y", scale=alt.Scale(zero=False, reverse=True)),
            tooltip=["frame", "x", "y"],
        )
        line = base.mark_line(color=theme["accent"], strokeWidth=3).encode(order="frame:Q")
        ends = data.iloc[[0, -1]].assign(point=["Start", "End"])
        markers = alt.Chart(ends).mark_point(size=160, filled=True).encode(
            x="x:Q", y="y:Q",
            color=alt.Color("point:N", title=None,
                            scale=alt.Scale(domain=["Start", "End"],
                                            range=["#1F9D55", "#D64545"])),
        )
        chart = (
            (line + markers)
            .properties(height=360, background="transparent")
            .configure_axis(labelColor=theme["soft"], titleColor=theme["soft"],
                            gridColor=theme["line"])
            .configure_legend(labelColor=theme["ink"])
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart, width="stretch", theme=None)
    except Exception as error:
        st.warning(f"Vehicle search is unavailable: {error}")


def show_results(result_dir, key_prefix, caption):
    """Metrics, charts, vehicle search and CSV buttons of one saved analysis."""
    try:
        tracks = pd.read_csv(result_dir / "track_summary_stable.csv")
        counts = pd.read_csv(result_dir / "vehicle_count_stable.csv")
        points = pd.read_csv(result_dir / "tracking_points_stable.csv")
        values = [
            ("Tracked Vehicles", f"{tracks['track_id'].nunique():,}"),
            ("Total Detections", f"{len(points):,}"),
            ("Frames Analyzed", f"{len(counts):,}"),
            ("Average Vehicles / Frame", f"{counts['vehicle_count'].mean():.2f}"),
            ("Maximum Vehicles", f"{counts['vehicle_count'].max():,}"),
            ("Average Track Duration", f"{tracks['track_duration_sec'].mean():.2f} s"),
        ]
        columns = st.columns(3, gap="medium") + st.columns(3, gap="medium")
        for column, (label, value) in zip(columns, values):
            column.metric(label, value)
        insight_charts(counts, tracks)
    except Exception as error:
        st.warning(f"Could not load the analysis summaries: {error}")

    vehicle_search(result_dir)
    st.caption(f"{caption}: {result_dir}")
    csv_download_buttons(result_dir, key_prefix)


def themed_chart(data, horizontal=False, height=None):
    """Draw existing chart data with colors that follow the selected theme."""
    frame = data.reset_index()
    frame.columns = ["label", "value"]
    if horizontal:
        chart = alt.Chart(frame).mark_bar(cornerRadiusEnd=4, size=16).encode(
            y=alt.Y("label:N", sort=None, title=None),
            x=alt.X("value:Q", title="Count"),
            tooltip=["label", "value"],
        )
    else:
        chart = alt.Chart(frame).mark_line().encode(
            x=alt.X("label:Q", title="Frame"),
            y=alt.Y("value:Q", title="Vehicles"),
            tooltip=["label", "value"],
        )
    chart = (
        chart.configure(background="transparent")
        .configure_mark(color=theme["accent"])
        .configure_axis(labelColor=theme["soft"], titleColor=theme["soft"],
                        gridColor=theme["line"], domainColor=theme["line"],
                        tickColor=theme["line"])
        .configure_view(strokeWidth=0)
    )
    if height:
        chart = chart.properties(height=height)
    st.altair_chart(chart, width="stretch", theme=None)


st.button(
    "☀️" if st.session_state.dark_mode else "🌙",
    key="theme_toggle",
    help="Light mode" if st.session_state.dark_mode else "Dark mode",
    on_click=toggle_theme,
)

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

    nav_labels = {
        "Dashboard": "⌂  Dashboard",
        "Existing sequence or video": "▣  Existing Results",
        "Upload New Video": "▶  Upload New Video",
        "Upload Sequence Folder": "▤  Upload Sequence Folder",
    }
    st.radio(
        "Navigation",
        PAGES,
        key="page",
        format_func=lambda value: nav_labels[value],
    )

    st.divider()

    st.markdown("""
    <div class="spec-card">
    <div class="spec-row"><span>Detection</span><span>YOLO11s</span></div>
    <div class="spec-row"><span>Tracking</span><span>BoT-SORT</span></div>
    <div class="spec-row"><span>Dataset</span><span>VisDrone2019</span></div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True, key="card_trails"):
        st.toggle(
            "Vehicle trails", value=True, key="show_trails",
            help="Draw the path line behind each vehicle. Applies to new analyses.",
        )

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

def dashboard_page():

    st.markdown(
        '<div class="section-heading">How it works</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4, gap="medium")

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
            <div class="feature-icon">📊</div>
            <div class="feature-title">Traffic Analysis</div>
            <div class="feature-description">
                Vehicle counts, classes, track durations and path history.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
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
            st.info(
                "No analysis results yet. Upload a video or a sequence folder, "
                f"or copy your previous result files into: {OUTPUT_DIR}"
            )
        else:
            st.caption(f"Showing results from: {find_dashboard_dir()}")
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
                with card():
                    st.markdown("#### Congestion distribution")
                    congestion = (
                        counts_data["congestion_level"]
                        .value_counts()
                        .reindex(["Low", "Medium", "High"], fill_value=0)
                    )
                    themed_chart(congestion, horizontal=True)
                    st.caption(
                        "Number of frames in each congestion level."
                    )

            with chart_col_2:
                with card():
                    st.markdown("#### Vehicle class distribution")
                    class_distribution = (
                        tracks_data["stable_class"]
                        .value_counts()
                        .sort_values(ascending=False)
                    )
                    themed_chart(class_distribution, horizontal=True)
                    st.caption("Number of unique tracked vehicles by stable class.")

            with card():
                st.markdown("#### Vehicles per frame")
                frame_counts = (
                    counts_data[["frame", "vehicle_count"]]
                    .sort_values("frame")
                    .set_index("frame")
                )
                themed_chart(frame_counts)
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

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        with card():
            st.markdown(
                '<div class="start-title">Existing sequence or video</div>'
                '<div class="start-text">Browse previously analyzed videos and image sequences.</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Open results", key="existing_btn", width="stretch",
                on_click=go_to, args=("Existing sequence or video",)
            )

    with col2:
        with card():
            st.markdown(
                '<div class="start-title">Upload new video</div>'
                '<div class="start-text">Upload a traffic video and start its analysis when ready.</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Upload video", key="upload_btn", width="stretch",
                on_click=go_to, args=("Upload New Video",)
            )

    with col3:
        with card():
            st.markdown(
                '<div class="start-title">Upload sequence folder</div>'
                '<div class="start-text">Upload a folder of ordered drone frames, then run analysis manually.</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Upload sequence", key="upload_sequence_btn", width="stretch",
                on_click=go_to, args=("Upload Sequence Folder",)
            )

# ==========================================
# EXISTING SEQUENCE
# ==========================================

def existing_page():

    st.markdown(
        '<div class="section-heading">Existing sequence or video</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-note">Select a saved sequence or upload a new one. '
        'New uploads are analyzed automatically and saved separately.</div>',
        unsafe_allow_html=True
    )

    # This page is for browsing saved results only. New image folders are
    # uploaded and explicitly analyzed on the dedicated Upload Sequence Folder page.

    saved_sequences = discover_saved_sequences()

    if saved_sequences:
        labels = list(saved_sequences.keys())
        preferred_label = st.session_state.pop("selected_sequence_label", None)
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
        with card():
            st.markdown("#### Sequence or video details")
            detail_cols = st.columns(4, gap="medium")
            detail_cols[0].markdown(
                f'**Sequence or video**\n\n{selected_sequence["source_name"]}'
            )
            detail_cols[1].markdown("**Detector**\n\nYOLO11s")
            detail_cols[2].markdown("**Tracker**\n\nBoT-SORT")
            detail_cols[3].markdown("**Classification**\n\nMajority Voting")

        # Metrics and charts now span the full page width below the video.
        show_results(selected_result_dir, "existing", "Saved results")

    else:
        st.info(
            "No saved sequence was found yet. Use Upload Sequence Folder or Upload New Video to add an analysis."
        )

    st.button(
        "Back to dashboard",
        key="back_btn",
        width="stretch",
        on_click=go_to,
        args=("Dashboard",)
    )

# ==========================================
# UPLOAD IMAGE SEQUENCE FOLDER
# ==========================================

def sequence_page():

    st.markdown(
        '<div class="section-heading">Upload sequence folder</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-note">Choose a folder containing image frames. The sequence will only be analyzed after you press Run Sequence Analysis.</div>',
        unsafe_allow_html=True
    )

    uploader_version = st.session_state.get("sequence_uploader_version", 0)
    sequence_uploader_key = f"sequence_folder_uploader_{uploader_version}"
    uploaded_sequence_images = st.file_uploader(
        "Choose sequence folder",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
        accept_multiple_files="directory",
        key=sequence_uploader_key,
        help="Select the complete folder of frames. Images are sorted naturally by filename.",
    )

    if uploaded_sequence_images:
        st.success(f"Selected {len(uploaded_sequence_images):,} image frames.")
        st.caption("The analysis will not start until you press the button below.")
        if st.button(
            "Run Sequence Analysis",
            key=f"run_sequence_analysis_{uploader_version}",
            type="primary",
            width="stretch",
        ):
            st.session_state.pop("latest_sequence_analysis", None)
            hide_old_content()
            try:
                with st.spinner("Analyzing the image sequence. This may take a while..."):
                    processed = process_uploaded_image_sequence(uploaded_sequence_images)
                st.session_state["latest_sequence_analysis"] = {
                    "run_dir": str(processed["result_dir"]),
                    "video_path": str(processed["video"]),
                    "source_name": processed["source_name"],
                }
                st.session_state["selected_sequence_label"] = (
                    f'{processed["source_name"]} — {processed["result_dir"].name}'
                )
                # A fresh widget key clears the previous folder selection so another
                # sequence can be uploaded immediately on this same page.
                st.session_state["sequence_uploader_version"] = uploader_version + 1
                st.rerun()
            except Exception as error:
                st.error(f"Sequence analysis failed: {error}")
                st.exception(error)

    latest_sequence = st.session_state.get("latest_sequence_analysis")
    if latest_sequence and Path(latest_sequence["video_path"]).exists():
        result_video = Path(latest_sequence["video_path"])
        result_dir = Path(latest_sequence["run_dir"])
        st.markdown('<div class="section-heading">Sequence analysis results</div>', unsafe_allow_html=True)
        st.video(str(result_video))
        show_results(result_dir, "sequence", "Results saved in")

    st.button(
        "Back to dashboard", key="sequence_back_btn", width="stretch",
        on_click=go_to, args=("Dashboard",)
    )

# ==========================================
# UPLOAD NEW VIDEO
# ==========================================

def video_page():

    st.markdown(
        '<div class="section-heading">New video analysis</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-note">Supported formats: MP4, AVI, MOV, MKV</div>',
        unsafe_allow_html=True
    )

    # A new key gives an empty uploader; saved results stay on disk.
    st.session_state.setdefault("video_round", 0)
    uploader_key = f"new_video_uploader_{st.session_state.video_round}"

    finished_name = st.session_state.pop("finished_video_name", None)
    if finished_name:
        st.success(f"Analysis completed: {finished_name}. You can upload a new video.")

    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv"],
        key=uploader_key
    )

    if uploaded_file is not None:
        st.success(f"Uploaded: {uploaded_file.name}")
        st.video(uploaded_file)

        if st.button(
            "Run vehicle analysis",
            key="run_new_video_analysis",
            width="stretch",
            type="primary",
        ):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            run_name = safe_filename(uploaded_file.name)
            run_dir = OUTPUT_DIR / f"{run_name}_analysis"
            run_dir.mkdir(parents=True, exist_ok=True)
            input_video_path = run_dir / f"input_{run_name}{Path(uploaded_file.name).suffix.lower()}"

            with open(input_video_path, "wb") as file:
                file.write(uploaded_file.getbuffer())

            st.session_state.pop("latest_video_analysis", None)
            hide_old_content()
            progress = st.progress(0, text="Preparing video...")
            status = st.empty()

            try:
                status.info("Loading YOLO11s and starting BoT-SORT tracking...")
                try:
                    result = analyze_uploaded_video(
                        input_video_path,
                        run_dir,
                        progress,
                        status,
                    )
                finally:
                    remove_file(input_video_path)
                st.session_state["latest_video_analysis"] = {
                    "run_dir": str(run_dir),
                    "video_path": str(result["video"]),
                    "source_name": uploaded_file.name,
                }
                progress.progress(1.0, text="Analysis completed.")
                st.session_state["finished_video_name"] = uploaded_file.name

            except Exception as error:
                status.error(f"Analysis failed: {error}")
                st.exception(error)
            else:
                # Empty the uploader for the next video; results stay below.
                st.session_state.video_round += 1
                st.rerun()

    latest = st.session_state.get("latest_video_analysis")
    if latest and Path(latest["video_path"]).exists():
        result_video = Path(latest["video_path"])
        result_dir = Path(latest["run_dir"])

        st.markdown(
            '<div class="section-heading">Analysis results</div>',
            unsafe_allow_html=True
        )
        st.video(str(result_video))

        show_results(result_dir, "video", "Results saved in")

    st.button(
        "Back to dashboard", key="video_back_btn", width="stretch",
        on_click=go_to, args=("Dashboard",)
    )


PAGE_VIEWS = {
    "Dashboard": dashboard_page,
    "Existing sequence or video": existing_page,
    "Upload Sequence Folder": sequence_page,
    "Upload New Video": video_page,
}
PAGE_VIEWS[page]()


# Open every page from the top
if st.session_state.get("last_page") != page:
    st.session_state.last_page = page
    st.session_state.scroll_count = st.session_state.get("scroll_count", 0) + 1
    st.html(
        f'''<script>
        // {st.session_state.scroll_count}
        document.querySelectorAll('[data-testid="stMain"]').forEach(el => el.scrollTo(0, 0));
        </script>''',
        unsafe_allow_javascript=True,
    )
