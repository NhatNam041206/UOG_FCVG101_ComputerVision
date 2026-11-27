"""[3] Streamlit UI. Layer 3: it only uploads or captures, picks a mode, calls assistant.run_mode() and shows the result.

Run:  streamlit run app.py
Flow: user input (upload | camera) + mode  ->  io_utils.decode_image_bytes  ->  assistant.run_mode [3.1]  ->  display ModeResult
      or Calibrate camera (upload | live capture)  ->  calibration.run_task1a [1A.R] / view_undistorted [1A.7]
"""
import subprocess

import streamlit as st

from src.assistant import MODES, _cached_model, run_mode
from src.calibration import run_task1a, view_undistorted
from src.config import load_config
from src.io_utils import decode_image_bytes, read_image, to_rgb


@st.cache_resource
def get_config():
    """[CFG] Load config once per app session."""
    return load_config()


@st.cache_resource
def warm_classifier(model_path_str, classes_path_str):
    """[3.0] Cache the Task 2 classifier across Streamlit reruns."""
    return _cached_model(model_path_str, classes_path_str)


def _pick_image(label, source, key_prefix):
    """Read one image from either st.file_uploader or st.camera_input and decode to BGR uint8."""
    if source == "Upload image":
        widget = st.file_uploader(label, type=["jpg", "jpeg", "png", "bmp"], key=f"{key_prefix}_upload")
    else:
        widget = st.camera_input(label, key=f"{key_prefix}_camera")
    if widget is None:
        return None
    return decode_image_bytes(widget.getvalue())


def _mode_params(mode, cfg):
    """Optional sidebar parameter overrides for the chosen mode (defaults come from cfg)."""
    s1a, s1b = cfg.task1a, cfg.task1b
    with st.sidebar:
        st.subheader(f"Parameters: {mode}")
        if mode == "undistort":
            return {"alpha": st.slider("Undistort alpha (0=crop, 1=all pixels)", 0.0, 1.0,
                                       float(s1a.undistort_alpha), 0.1)}
        if mode == "filter":
            default_noise = s1b.noise_tests[0]
            noise_kind = st.selectbox("Synthetic noise", ["gaussian", "salt_pepper", "none"], index=0)
            default_lvl = float(default_noise["level"]) if noise_kind == default_noise["kind"] else (
                20.0 if noise_kind == "gaussian" else 0.05)
            max_lvl = 80.0 if noise_kind == "gaussian" else 0.30
            step_lvl = 5.0 if noise_kind == "gaussian" else 0.01
            noise_level = st.slider("Noise level", 0.0, max_lvl, default_lvl, step_lvl) if noise_kind != "none" else 0.0
            return {
                "ksize": st.select_slider("Kernel size (odd)", options=[3, 5, 7, 9, 11], value=int(s1b.kernel_size)),
                "sigma": st.slider("Gaussian sigma", 0.3, 4.0, float(s1b.gaussian_sigma), 0.1),
                "method": st.selectbox("Method", ["opencv", "scratch"], index=0),
                "noise_kind": noise_kind,
                "noise_level": noise_level,
            }
        if mode == "frequency":
            return {
                "kind": st.selectbox("Filter kind", ["lowpass", "highpass"], index=0),
                "profile": st.selectbox("Mask profile", ["ideal", "gaussian", "butterworth"], index=0),
                "radius": st.slider("Cut-off radius (px)", 5, 120, int(s1b.fft_radius), 1),
                "order": st.slider("Butterworth order", 1, 6, int(s1b.butterworth_order), 1),
            }
        if mode == "edges":
            auto_t = st.checkbox("Auto Canny thresholds (median)", value=False)
            low = st.slider("Canny low", 10, 200, int(s1b.canny_low), 5, disabled=auto_t)
            high = st.slider("Canny high", 20, 255, int(s1b.canny_high), 5, disabled=auto_t)
            return {
                "low": low,
                "high": high,
                "blur_ksize": st.select_slider("Blur kernel", options=[3, 5, 7], value=int(s1b.edge_blur_ksize)),
                "blur_sigma": st.slider("Blur sigma", 0.5, 3.0, float(s1b.edge_blur_sigma), 0.1),
                "auto_threshold": auto_t,
            }
        if mode == "features":
            return {
                "detector": st.selectbox("Detector", list(s1b.detectors_compare), index=0),
                "ratio": st.slider("Lowe ratio threshold", 0.50, 0.95, float(s1b.ratio_threshold), 0.05),
                "use_ransac": st.checkbox("RANSAC homography inliers", value=bool(s1b.use_ransac)),
                "reproj_threshold": st.slider("RANSAC threshold (px)", 1.0, 15.0,
                                              float(s1b.ransac_threshold_px), 0.5),
            }
        st.caption("Uses trained MobileNetV3 in artifacts/model.pth.")
        return {}


def _render_calibration_section(cfg):
    """[1A.R] Calibrate camera section with Upload photos or Live guided capture."""
    st.subheader("Calibrate camera (Task 1A)")
    cal_choice = st.radio("Calibration source", ["Upload photos", "Live camera capture"], horizontal=True)
    report = None
    try:
        if cal_choice == "Upload photos":
            files = st.file_uploader("Upload checkerboard photos (same camera, same resolution)",
                                     type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True,
                                     key="cal_uploads")
            if st.button("Run calibration on uploaded photos", disabled=not files):
                uploads = [(f.name, f.getvalue()) for f in files]
                report = run_task1a(cfg, source="upload", uploads=uploads)
        else:
            st.caption("Opens tools/task1a/capture_checker_task1a.py in a local window; press Q in that window when done.")
            if st.button("Open live guided capture & calibrate"):
                report = run_task1a(cfg, source="camera")
        if st.button("Open live BEFORE | AFTER undistort viewer"):
            view_undistorted(cfg, source="camera")
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as err:
        st.error(str(err))
        return

    if report is not None:
        st.success(f"Calibration complete: {len(report.accepted)} views accepted, "
                   f"RMS {report.calibration.rms_px:.4f} px, mean error {report.mean_error_px:.4f} px.")
        st.table([{"file": name, "mean_px": round(m, 4), "rms_px": round(r, 4)}
                  for name, m, r in report.view_errors])
        before_after = cfg.paths.results / "task1a" / "before_after.jpg"
        if before_after.is_file():
            st.image(to_rgb(read_image(before_after)), caption="results/task1a/before_after.jpg")


def main():
    st.title("FCVG101 Vision Inspection Assistant")
    cfg = get_config()

    mode = st.selectbox("What do you want to do?", list(MODES))
    params = _mode_params(mode, cfg)
    input_source = st.radio("Image input", ["Upload image", "Camera"], horizontal=True)
    if mode == "undistort" and input_source == "Camera":
        st.caption("Note: undistort requires a frame matching the calibrated resolution (640x480).")

    try:
        image = _pick_image("Image", input_source, key_prefix=f"{mode}_1")
        image_2 = (_pick_image("Second image (features only)", input_source, key_prefix=f"{mode}_2")
                   if mode == "features" else None)
        if image is None or (mode == "features" and image_2 is None):
            st.info("Provide two images to match features." if mode == "features"
                    else "Upload an image or take a camera snapshot to start.")
        else:
            if mode == "classify":
                warm_classifier(str(cfg.paths.artifacts / "model.pth"),
                                str(cfg.paths.artifacts / "classes.json"))
            result = run_mode(mode, image, cfg, image_2=image_2, params=params)
            if result.message:
                st.info(result.message)
            cols = st.columns(min(len(result.images), 2)) if len(result.images) > 1 else [st]
            for idx, (caption, img) in enumerate(result.images.items()):
                cols[idx % len(cols)].image(to_rgb(img), caption=caption)
            if result.numbers:
                st.table(result.numbers)
    except NotImplementedError as err:
        st.warning(f"Step {err} is not built yet.")
    except (ValueError, FileNotFoundError) as err:
        st.error(str(err))

    st.divider()
    with st.expander("Calibrate camera (Task 1A)", expanded=False):
        _render_calibration_section(cfg)


if __name__ == "__main__":
    main()
