# Reduksi Noise & Restorasi Citra Low-Light Berbasis Deep Learning

Repositori ini berisi implementasi penelitian dan aplikasi web untuk reduksi noise serta restorasi citra minim cahaya (*low-light*) menggunakan **PyTorch** dan **ONNX Runtime**, dengan perbandingan antara model baseline **DnCNN** dan model usulan **Residual CNN + Feature Attention**.

- **Live Demo (Streamlit Cloud):** https://reduksi-noise-citra-low-light-vekwbvwuqhwkxf3aqhcwhj.streamlit.app/

---

## Struktur Repositori

```text
Reduksi-Noise-Citra-Low-Light/
├── app.py                              # Aplikasi web Streamlit untuk inferensi dan evaluasi
├── requirements.txt                    # Daftar dependensi Python
├── notebooks/
│   └── FINAL_TRAINING_MODEL.ipynb      # Notebook final pelatihan model (Google Colab GPU)
├── src/
│   ├── models.py                       # Implementasi arsitektur PyTorch
│   └── train.py                        # Skrip pelatihan, evaluasi, dan ekspor ONNX
├── models_onnx/
│   ├── dncnn_baseline.onnx             # Bobot model baseline DnCNN terlatih
│   └── proposed_res_attention.onnx     # Bobot model usulan terlatih (120 epoch)
└── samples/
    ├── low/                            # Citra uji low-light dari LOL Dataset (eval15)
    └── high/                           # Citra referensi ground truth (eval15)
```

---

## Dataset

Pelatihan dan evaluasi menggunakan **LOL (Low-Light) Dataset**:
- **Data Latih (`our485`):** 485 pasang citra RGB (`low` dan `high`, resolusi 600×400 piksel).
- **Data Uji (`eval15`):** 15 pasang citra independen untuk pengujian kuantitatif dan visual.

---

## Hasil Evaluasi (`eval15`)

| Metode / Model | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | Ukuran Model |
| :--- | :---: | :---: | :---: | :---: |
| Input Low-Light (Asli) | 7.77 | 0.1914 | 0.3914 | — |
| Filter Klasik (Gaussian Blur) | 7.75 | 0.1802 | 0.3914 | — |
| Baseline — DnCNN (40 Epoch) | 18.12 | 0.7622 | 0.1116 | 0.36 MB |
| **Proposed — Residual Attention (120 Epoch)** | **21.28** | **0.8323** | **0.0856** | **3.57 MB** |

Detail proses pelatihan, kurva evaluasi, dan visualisasi hasil dapat dilihat langsung pada notebook [notebooks/FINAL_TRAINING_MODEL.ipynb](notebooks/FINAL_TRAINING_MODEL.ipynb).

---

## Menjalankan Aplikasi Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```
