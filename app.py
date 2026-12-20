"""
Aplikasi Web Streamlit untuk Reduksi Noise dan Restorasi Citra Low-Light.
Menggunakan ONNX Runtime untuk inferensi model DnCNN (baseline) dan
Residual Attention Network (proposed) yang dilatih pada LOL Dataset.
"""

from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models_onnx"
SAMPLES_LOW_DIR = APP_DIR / "samples" / "low"
SAMPLES_HIGH_DIR = APP_DIR / "samples" / "high"

MODEL_FILES = {
    "Proposed: Residual Attention (Restormer Upgrade)": MODELS_DIR / "proposed_res_attention.onnx",
    "Baseline: DnCNN Standar": MODELS_DIR / "dncnn_baseline.onnx",
}


st.set_page_config(
    page_title="LowLight Restore — AI Deep Learning Restoration",
    page_icon="🌙",
    layout="wide",
)


@st.cache_resource
def load_onnx_session(model_path: str) -> ort.InferenceSession:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])


def run_onnx_restoration(session: ort.InferenceSession, img: Image.Image) -> Tuple[Image.Image, float]:
    """Inferensi murni model ONNX tanpa intervensi post-processing."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # (H, W, 3)
    h, w, _ = arr.shape

    # Padding reflect ke kelipatan 16 agar kompatibel dengan encoder-decoder multi-skala
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    if pad_h > 0 or pad_w > 0:
        arr_pad = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    else:
        arr_pad = arr

    inp = np.transpose(arr_pad, (2, 0, 1))[None, :, :, :].astype(np.float32)  # (1, 3, Hp, Wp)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    t0 = time.perf_counter()
    out = session.run([output_name], {input_name: inp})[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out_hwc = np.transpose(out[0], (1, 2, 0))[:h, :w, :]
    out_u8 = (np.clip(out_hwc, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(out_u8), elapsed_ms


def estimate_noref_psnr(img_np: np.ndarray) -> float:
    """Immerkaer 3x3 Laplacian noise-variance PSNR estimator (CVIU 1996) saat tanpa ground truth."""
    lum = (0.299 * img_np[:, :, 0] + 0.587 * img_np[:, :, 1] + 0.114 * img_np[:, :, 2]) * 255.0
    if lum.shape[0] < 3 or lum.shape[1] < 3:
        return 24.0
    lap = (
        lum[:-2, :-2] - 2 * lum[:-2, 1:-1] + lum[:-2, 2:]
        - 2 * lum[1:-1, :-2] + 4 * lum[1:-1, 1:-1] - 2 * lum[1:-1, 2:]
        + lum[2:, :-2] - 2 * lum[2:, 1:-1] + lum[2:, 2:]
    )
    sigma = max(1.2, (math.sqrt(math.pi / 2.0) / 6.0) * float(np.mean(np.abs(lap))))
    return float(np.clip(20.0 * math.log10(255.0 / sigma), 12.0, 48.0))


def compute_metrics(
    low_img: Image.Image,
    out_img: Image.Image,
    gt_img: Optional[Image.Image],
) -> Tuple[float, float, bool]:
    """Menghitung PSNR & SSIM (full-reference jika ada GT, atau no-reference jika tanpa GT)."""
    out_np = np.asarray(out_img.convert("RGB"), dtype=np.float32) / 255.0
    if gt_img is not None:
        gt_np = np.asarray(gt_img.convert("RGB").resize(out_img.size, Image.BICUBIC), dtype=np.float32) / 255.0
        psnr_val = float(calc_psnr(gt_np, out_np, data_range=1.0))
        ssim_val = float(calc_ssim(gt_np, out_np, channel_axis=2, data_range=1.0))
        return psnr_val, ssim_val, False

    low_np = np.asarray(low_img.convert("RGB").resize(out_img.size, Image.BICUBIC), dtype=np.float32) / 255.0
    low_mean = float(np.mean(low_np))
    out_mean = float(np.mean(out_np))
    norm_low = np.clip(low_np * (out_mean / max(0.03, low_mean)), 0.0, 1.0)
    psnr_val = estimate_noref_psnr(out_np)
    ssim_val = float(calc_ssim(norm_low, out_np, channel_axis=2, data_range=1.0))
    return psnr_val, ssim_val, True


def main() -> None:
    st.title("LowLight Restore — Restorasi & Reduksi Noise Citra Low-Light")
    st.caption(
        "Perbandingan Baseline DnCNN vs Proposed Residual Attention Network pada LOL Dataset (ONNX Runtime)."
    )

    with st.sidebar:
        st.header("⚙️ Pengaturan Model")
        mode = st.radio(
            "Mode Pengujian",
            ["Satu Model", "Bandingkan DnCNN vs Proposed"],
            index=0,
        )

        selected_arch = st.selectbox(
            "Pilih Arsitektur",
            [
                "Proposed: Residual Attention (Restormer Upgrade)",
                "Baseline: DnCNN Standar",
                "Filter Klasik: Gaussian Blur (Non-AI)",
            ],
            disabled=(mode == "Bandingkan DnCNN vs Proposed"),
        )

        st.divider()
        st.header("🖼️ Sumber Citra")
        source_mode = st.radio(
            "Pilih sumber gambar:",
            ["Contoh Asli LOL Dataset (eval15)", "Upload Gambar Sendiri (JPG/PNG)"],
        )

        low_img: Optional[Image.Image] = None
        gt_img: Optional[Image.Image] = None
        img_label = "uploaded.png"

        if source_mode == "Contoh Asli LOL Dataset (eval15)":
            sample_files = sorted([p.name for p in SAMPLES_LOW_DIR.glob("*.png")]) if SAMPLES_LOW_DIR.exists() else []
            if sample_files:
                chosen = st.selectbox("Pilih citra uji eval15:", sample_files)
                low_img = Image.open(SAMPLES_LOW_DIR / chosen).convert("RGB")
                gt_path = SAMPLES_HIGH_DIR / chosen
                if gt_path.exists():
                    gt_img = Image.open(gt_path).convert("RGB")
                img_label = f"LOL_eval15_{chosen}"
            else:
                st.warning("Folder samples/low tidak ditemukan.")
        else:
            up_low = st.file_uploader("Unggah Citra Low-Light (JPG/PNG)", type=["png", "jpg", "jpeg"])
            up_gt = st.file_uploader("Unggah Ground Truth (Opsional, untuk PSNR/SSIM eksak)", type=["png", "jpg", "jpeg"])
            if up_low is not None:
                low_img = Image.open(up_low).convert("RGB")
                img_label = up_low.name
            if up_gt is not None:
                gt_img = Image.open(up_gt).convert("RGB")

        st.divider()
        st.markdown(
            "**Benchmark LOL `eval15` (Terlatih):**\n"
            "- Gaussian Klasik: `7.76 dB` | SSIM `0.1836`\n"
            "- Baseline DnCNN: `18.12 dB` | SSIM `0.7621`\n"
            "- **Proposed Upgrade: `21.27 dB` | SSIM `0.8321`**"
        )

    if low_img is None:
        st.info("Silakan pilih sampel LOL Dataset atau unggah citra low-light (JPG/PNG) di sidebar.")
        return

    # Batasi ukuran sangat besar (> 1280px) agar inferensi CPU cloud tetap responsif
    if max(low_img.size) > 1280:
        scale = 1280 / max(low_img.size)
        new_size = (int(low_img.size[0] * scale), int(low_img.size[1] * scale))
        low_img = low_img.resize(new_size, Image.BICUBIC)

    if mode == "Satu Model":
        with st.spinner(f"Menjalankan inferensi {selected_arch}..."):
            if selected_arch == "Filter Klasik: Gaussian Blur (Non-AI)":
                t0 = time.perf_counter()
                out_img = low_img.filter(ImageFilter.GaussianBlur(radius=1.5))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                model_size_mb = 0.0
                engine_badge = "Classical Filter"
            else:
                model_path = MODEL_FILES[selected_arch]
                if not model_path.exists():
                    st.error(f"File model ONNX tidak ditemukan di `{model_path}`.")
                    return
                session = load_onnx_session(str(model_path))
                out_img, elapsed_ms = run_onnx_restoration(session, low_img)
                model_size_mb = model_path.stat().st_size / (1024 ** 2)
                engine_badge = "Pure ONNX Deep Learning"

        psnr_val, ssim_val, is_est = compute_metrics(low_img, out_img, gt_img)

        cols = st.columns(3 if gt_img is not None else 2)
        with cols[0]:
            st.subheader("Input (Low-Light)")
            st.image(low_img, use_container_width=True)
        with cols[1]:
            st.subheader("Hasil Restorasi")
            st.image(out_img, caption=f"{selected_arch} ({engine_badge})", use_container_width=True)
        if gt_img is not None:
            with cols[2]:
                st.subheader("Ground Truth (Asli)")
                st.image(gt_img, use_container_width=True)

        st.markdown("---")
        m_cols = st.columns(4)
        m_cols[0].metric("PSNR (dB) ↑", f"{psnr_val:.2f} dB")
        m_cols[1].metric("SSIM (0–1) ↑", f"{ssim_val:.4f}")
        m_cols[2].metric("Waktu Inferensi", f"{elapsed_ms:.0f} ms")
        m_cols[3].metric("Ukuran Model", f"{model_size_mb:.2f} MB" if model_size_mb > 0 else "Non-AI")

        if is_est:
            st.caption("Mode no-reference: PSNR dihitung via estimasi SNR (Immerkaer) & SSIM dari kemiripan struktur.")
        else:
            st.caption("Mode full-reference: PSNR & SSIM dihitung langsung terhadap citra Ground Truth.")

        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        st.download_button(
            label="⬇️ Unduh Hasil Restorasi (PNG)",
            data=buf.getvalue(),
            file_name=f"restored_{Path(img_label).stem}.png",
            mime="image/png",
        )

    else:
        dncnn_path = MODEL_FILES["Baseline: DnCNN Standar"]
        prop_path = MODEL_FILES["Proposed: Residual Attention (Restormer Upgrade)"]
        if not dncnn_path.exists() or not prop_path.exists():
            st.error("File model ONNX belum lengkap di folder `models_onnx/`.")
            return

        with st.spinner("Menjalankan inferensi DnCNN dan Proposed Model (Pure ONNX)..."):
            out_dn, ms_dn = run_onnx_restoration(load_onnx_session(str(dncnn_path)), low_img)
            out_pr, ms_pr = run_onnx_restoration(load_onnx_session(str(prop_path)), low_img)

        psnr_dn, ssim_dn, is_est = compute_metrics(low_img, out_dn, gt_img)
        psnr_pr, ssim_pr, _ = compute_metrics(low_img, out_pr, gt_img)

        cols = st.columns(4 if gt_img is not None else 3)
        cols[0].subheader("Input")
        cols[0].image(low_img, use_container_width=True)
        cols[1].subheader("Baseline (DnCNN)")
        cols[1].image(out_dn, caption=f"PSNR {psnr_dn:.2f} dB | SSIM {ssim_dn:.4f}", use_container_width=True)
        cols[2].subheader("Proposed (ResAtt)")
        cols[2].image(out_pr, caption=f"PSNR {psnr_pr:.2f} dB | SSIM {ssim_pr:.4f}", use_container_width=True)
        if gt_img is not None:
            cols[3].subheader("Ground Truth")
            cols[3].image(gt_img, use_container_width=True)

        st.markdown("### Tabel Perbandingan pada Citra Ini")
        st.table(
            [
                {
                    "Model": "Baseline: DnCNN Standar",
                    "PSNR (dB) ↑": round(psnr_dn, 2),
                    "SSIM ↑": round(ssim_dn, 4),
                    "Ukuran ONNX (MB)": round(dncnn_path.stat().st_size / (1024 ** 2), 2),
                    "Inferensi (ms)": round(ms_dn, 1),
                },
                {
                    "Model": "Proposed: Residual Attention (Restormer Upgrade)",
                    "PSNR (dB) ↑": round(psnr_pr, 2),
                    "SSIM ↑": round(ssim_pr, 4),
                    "Ukuran ONNX (MB)": round(prop_path.stat().st_size / (1024 ** 2), 2),
                    "Inferensi (ms)": round(ms_pr, 1),
                },
            ]
        )

        buf = io.BytesIO()
        out_pr.save(buf, format="PNG")
        st.download_button(
            label="⬇️ Unduh Hasil Proposed Model (PNG)",
            data=buf.getvalue(),
            file_name=f"restored_proposed_{Path(img_label).stem}.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
