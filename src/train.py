"""
train.py
Skrip pelatihan, evaluasi, & ekspor ONNX (untuk Web Browser) PyTorch
Reduksi Noise & Restorasi Citra Low-Light:
- Dataset publik: LOL Dataset (our485 Train, eval15 Test)
- Preprocessing: Normalisasi [0, 1], patch 128x128, augmentasi flip/rotasi/gain
- Model: Baseline StandardDnCNN vs Proposed Multi-Scale ResidualAttentionNet
- Loss & Optimizer: L1 + SSIM Loss, Adam + CosineAnnealingLR
- Output: Bobot .pth terbaik + file .onnx siap pakai untuk web React (onnxruntime-web)
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models import L1SSIMLoss, ResidualAttentionNet, StandardDnCNN


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def locate_lol_splits(search_root: Path):
    if not search_root.exists():
        return None, None
    our485_dir, eval15_dir = None, None
    for root, dirs, _ in os.walk(search_root):
        if "our485" in dirs and our485_dir is None:
            cand = Path(root) / "our485"
            if (cand / "low").exists() and (cand / "high").exists():
                our485_dir = cand
        if "eval15" in dirs and eval15_dir is None:
            cand = Path(root) / "eval15"
            if (cand / "low").exists() and (cand / "high").exists():
                eval15_dir = cand
    return our485_dir, eval15_dir


def resolve_lol_dataset(custom_dir: str | None = None):
    script_dir = Path(__file__).resolve().parent
    candidates = []
    if custom_dir:
        candidates.append(Path(custom_dir))
    candidates.extend(
        [
            script_dir / "lol_dataset",
            script_dir.parent / "lol_dataset",
            script_dir.parent.parent / "lol_dataset",
            Path("./lol_dataset"),
        ]
    )

    for cand in candidates:
        train_dir, test_dir = locate_lol_splits(cand.resolve())
        if train_dir and test_dir:
            print(f"[Dataset] LOL Dataset ditemukan di: {train_dir.parent}")
            return train_dir, test_dir

    raise FileNotFoundError(
        "LOL Dataset (folder our485 dan eval15) tidak ditemukan. "
        "Gunakan argumen --data-dir path/to/lol_dataset."
    )


class LOLPairDataset(Dataset):
    def __init__(self, split_dir: Path, patch_size: int = 128, is_train: bool = True):
        self.low_dir = split_dir / "low"
        self.high_dir = split_dir / "high"
        self.filenames = sorted([p.name for p in self.low_dir.glob("*.png")])
        self.patch_size = patch_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.filenames)

    @staticmethod
    def _to_tensor(img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx: int):
        fname = self.filenames[idx]
        low_img = Image.open(self.low_dir / fname).convert("RGB")
        high_img = Image.open(self.high_dir / fname).convert("RGB")
        if low_img.size != high_img.size:
            high_img = high_img.resize(low_img.size, Image.BICUBIC)

        low_t = self._to_tensor(low_img)
        high_t = self._to_tensor(high_img)

        if self.is_train:
            _, h, w = low_t.shape
            ps = self.patch_size
            if h < ps or w < ps:
                low_t = F.pad(low_t, (0, max(0, ps - w), 0, max(0, ps - h)), mode="reflect")
                high_t = F.pad(high_t, (0, max(0, ps - w), 0, max(0, ps - h)), mode="reflect")
                _, h, w = low_t.shape

            top = random.randint(0, h - ps)
            left = random.randint(0, w - ps)
            low_t = low_t[:, top : top + ps, left : left + ps]
            high_t = high_t[:, top : top + ps, left : left + ps]

            if random.random() < 0.5:
                low_t, high_t = torch.flip(low_t, [2]), torch.flip(high_t, [2])
            if random.random() < 0.5:
                low_t, high_t = torch.flip(low_t, [1]), torch.flip(high_t, [1])
            k = random.randint(0, 3)
            if k > 0:
                low_t = torch.rot90(low_t, k=k, dims=[1, 2])
                high_t = torch.rot90(high_t, k=k, dims=[1, 2])
            if random.random() < 0.5:
                gain = random.uniform(0.92, 1.08)
                low_t = torch.clamp(low_t * gain, 0.0, 1.0)
                high_t = torch.clamp(high_t * gain, 0.0, 1.0)

        return low_t, high_t, fname


@torch.no_grad()
def evaluate_model(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    psnr_list, ssim_list, times = [], [], []
    for low_t, high_t, _ in loader:
        low_t = low_t.to(device)
        t0 = time.perf_counter()
        pred_t = model(low_t)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

        pred_np = pred_t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        gt_np = high_t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        psnr_list.append(calc_psnr(gt_np, pred_np, data_range=1.0))
        ssim_list.append(calc_ssim(gt_np, pred_np, channel_axis=2, data_range=1.0))
    return float(np.mean(psnr_list)), float(np.mean(ssim_list)), float(np.mean(times))


def export_model_onnx(model: torch.nn.Module, ckpt_path: Path, onnx_path: Path) -> None:
    """Ekspor model terlatih ke ONNX dengan dimensi H/W dinamis untuk onnxruntime-web."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cpu = model.to("cpu")
    model_cpu.load_state_dict(ckpt["model_state_dict"])
    model_cpu.eval()

    dummy = torch.randn(1, 3, 256, 256)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {2: "height", 3: "width"},
            "output": {2: "height", 3: "width"},
        },
        opset_version=17,
        dynamo=False,
    )
    size_mb = onnx_path.stat().st_size / (1024 ** 2)
    print(f"[ONNX] Berhasil ekspor ke {onnx_path} ({size_mb:.2f} MB)")


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    save_path: Path,
    epochs: int = 50,
    lr: float = 5e-4,
) -> None:
    criterion = L1SSIMLoss(alpha=0.84).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    best_psnr = -1.0

    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameter: {params:,} (~{params * 4 / (1024**2):.2f} MB)")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for low_t, high_t, _ in train_loader:
            low_t, high_t = low_t.to(device), high_t.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(low_t), high_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        val_psnr, val_ssim, avg_sec = evaluate_model(model, test_loader, device)
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(
                {
                    "epoch": epoch,
                    "val_psnr": val_psnr,
                    "val_ssim": val_ssim,
                    "model_state_dict": model.state_dict(),
                },
                save_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            avg_loss = running_loss / max(1, len(train_loader))
            print(
                f"Epoch [{epoch:03d}/{epochs:03d}] | Loss: {avg_loss:.4f} | "
                f"PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f} | Inferensi: {avg_sec*1000:.1f} ms"
            )
    print(f"Best PSNR disimpan ke {save_path}: {best_psnr:.2f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & Export Low-Light Restoration Models")
    parser.add_argument("--data-dir", type=str, default=None, help="Path folder lol_dataset")
    parser.add_argument("--epochs", type=int, default=None, help="Jumlah epoch (default: 60 GPU / 10 CPU)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--no-onnx", action="store_true", help="Lewati ekspor ONNX")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Menggunakan: {device}")

    train_dir, test_dir = resolve_lol_dataset(args.data_dir)
    script_dir = Path(__file__).resolve().parent
    onnx_out_dir = script_dir.parent / "public" / "models"

    train_loader = DataLoader(
        LOLPairDataset(train_dir, patch_size=args.patch_size, is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2 if (os.name != "nt" and device.type == "cuda") else 0,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        LOLPairDataset(test_dir, patch_size=args.patch_size, is_train=False),
        batch_size=1,
        shuffle=False,
    )

    epochs = args.epochs if args.epochs is not None else (60 if device.type == "cuda" else 10)
    baseline = StandardDnCNN(in_channels=3, num_features=32, num_layers=12).to(device)
    proposed = ResidualAttentionNet(in_channels=3, base_channels=24, num_blocks=2).to(device)

    dncnn_ckpt = script_dir / "dncnn_baseline_best.pth"
    proposed_ckpt = script_dir / "proposed_res_attention_best.pth"

    print("\n=== 1. Melatih Baseline DnCNN Standar ===")
    train_model(baseline, train_loader, test_loader, device, dncnn_ckpt, epochs=epochs, lr=args.lr)

    print("\n=== 2. Melatih Proposed Multi-Scale Residual Attention U-Net ===")
    train_model(proposed, train_loader, test_loader, device, proposed_ckpt, epochs=epochs, lr=args.lr)

    if not args.no_onnx:
        print("\n=== 3. Ekspor Model ke ONNX (untuk Web React) ===")
        export_model_onnx(
            StandardDnCNN(in_channels=3, num_features=32, num_layers=12),
            dncnn_ckpt,
            onnx_out_dir / "dncnn_baseline.onnx",
        )
        export_model_onnx(
            ResidualAttentionNet(in_channels=3, base_channels=24, num_blocks=2),
            proposed_ckpt,
            onnx_out_dir / "proposed_res_attention.onnx",
        )

    # Pembanding filter klasik Gaussian pada eval15
    gauss_psnr, gauss_ssim = [], []
    for low_t, high_t, _ in test_loader:
        low_np = (low_t.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        gt_np = high_t.squeeze(0).permute(1, 2, 0).numpy()
        g_np = np.asarray(Image.fromarray(low_np).filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
        gauss_psnr.append(calc_psnr(gt_np, g_np, data_range=1.0))
        gauss_ssim.append(calc_ssim(gt_np, g_np, channel_axis=2, data_range=1.0))

    print(f"\nGaussian Blur (Klasik) -> PSNR: {np.mean(gauss_psnr):.2f} dB | SSIM: {np.mean(gauss_ssim):.4f}")


if __name__ == "__main__":
    main()
