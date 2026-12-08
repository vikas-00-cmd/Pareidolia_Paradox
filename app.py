import math
import zipfile
from pathlib import Path

import albumentations as A
import cv2
import gdown
import numpy as np
import pandas as pd
import streamlit as st
import timm
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2

APP_DIR = Path(__file__).resolve().parent
WORK_DIR = APP_DIR / "working"
CKPT_DIR = WORK_DIR / "checkpoints"
GDRIVE_FILE_ID = "12__1olwQ3HOfmKlDP5cpm_c8lA2xa58a"

BACKBONE = "convnext_tiny"
IMG_SIZE = 224
CROP_SIZE = 180
PAD_PIXELS = 60
NUM_FOLDS = 5
DEFAULT_THRESHOLD = 0.520


class LunarClassifier(nn.Module):
    """Hybrid ConvNeXt-Tiny + Azimuth MLP classifier matching train.py."""

    def __init__(self, backbone: str = BACKBONE):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0)
        in_features = self.backbone.num_features
        self.az_mlp = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features + 32, 1))

    def forward(self, x: torch.Tensor, az: torch.Tensor) -> torch.Tensor:
        img_feats = self.backbone(x)
        az_feats = self.az_mlp(az)
        combined = torch.cat([img_feats, az_feats], dim=1)
        return self.head(combined)


def get_val_transforms() -> A.Compose:
    return A.Compose(
        [
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def physics_normalize_image(img_gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by -sun_azimuth_angle with reflection padding to standardize lighting."""
    img_pad = cv2.copyMakeBorder(
        img_gray, PAD_PIXELS, PAD_PIXELS, PAD_PIXELS, PAD_PIXELS, cv2.BORDER_REFLECT
    )
    h, w = img_pad.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, -angle, 1.0)
    rotated = cv2.warpAffine(
        img_pad, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    c_x, c_y = center
    half = CROP_SIZE // 2
    cropped = rotated[c_y - half : c_y + half, c_x - half : c_x + half]
    return cv2.resize(cropped, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def ensure_weights_downloaded() -> list[Path]:
    """Ensure all 5 fold checkpoints exist locally, downloading from Google Drive if needed."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    expected = [CKPT_DIR / f"fold{fold}_best.pt" for fold in range(NUM_FOLDS)]
    if all(p.exists() for p in expected):
        return expected

    zip_path = WORK_DIR / "model_weights.zip"
    downloaded = gdown.download(id=GDRIVE_FILE_ID, output=str(zip_path), quiet=False)
    if not downloaded or not zip_path.exists():
        raise RuntimeError(
            "Failed to download model weights from Google Drive. "
            "Check your internet connection or Google Drive sharing permissions."
        )

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name.endswith(".pt"):
                target = CKPT_DIR / name
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())

    zip_path.unlink(missing_ok=True)
    return [p for p in expected if p.exists()]


@st.cache_resource(show_spinner="Loading 5-fold ConvNeXt-Tiny ensemble...")
def load_ensemble():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_paths = ensure_weights_downloaded()
    if not ckpt_paths:
        raise FileNotFoundError(f"No .pt checkpoint files found in {CKPT_DIR}")

    models = []
    for ckpt in ckpt_paths:
        model = LunarClassifier(BACKBONE).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        models.append((ckpt.name, model))
    return models, device


def predict_single(
    models: list[tuple[str, nn.Module]],
    device: str,
    norm_gray: np.ndarray,
    angle: float,
) -> tuple[float, dict[str, float]]:
    rgb = cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2RGB)
    tensor_img = get_val_transforms()(image=rgb)["image"].unsqueeze(0).to(device)

    az_norm = angle / 360.0
    az_tensor = torch.tensor(
        [[math.sin(az_norm * 2 * math.pi), math.cos(az_norm * 2 * math.pi)]],
        dtype=torch.float32,
        device=device,
    )

    fold_probs = {}
    with torch.no_grad():
        for name, model in models:
            logits = model(tensor_img, az_tensor)
            prob = float(torch.sigmoid(logits).item())
            fold_probs[name] = prob

    mean_prob = float(np.mean(list(fold_probs.values())))
    return mean_prob, fold_probs


def load_local_metadata() -> dict[str, tuple[pd.DataFrame, Path]]:
    datasets = {}
    sample_csv = APP_DIR / "samples" / "sample_metadata.csv"
    sample_dir = APP_DIR / "samples"
    if sample_csv.exists() and sample_dir.exists():
        datasets["Bundled Sample Dataset"] = (pd.read_csv(sample_csv), sample_dir)

    test_csv = APP_DIR / "Test" / "test_metadata.csv"
    test_dir = APP_DIR / "Test" / "eval_images" / "eval_images"
    if test_csv.exists() and test_dir.exists():
        datasets["Test Set (Unlabeled)"] = (pd.read_csv(test_csv), test_dir)

    train_csv = APP_DIR / "Train" / "train_metadata.csv"
    train_dir = APP_DIR / "Train" / "train_images" / "train_images"
    if train_csv.exists() and train_dir.exists():
        datasets["Train Set (Labeled)"] = (pd.read_csv(train_csv), train_dir)

    return datasets


def main():
    st.set_page_config(
        page_title="Pareidolia Paradox | Lunar Surface Classifier",
        page_icon="🌑",
        layout="wide",
    )

    st.title("🌑 Pareidolia Paradox: Lunar Surface Classifier")
    st.caption(
        "5-Fold ConvNeXt-Tiny Ensemble with Physics-Aware Sun Azimuth Normalization "
        "(Distinguishing Craters / Depth from Mounds / Rise)"
    )

    local_datasets = load_local_metadata()

    with st.sidebar:
        st.header("Data source")
        use_sample = st.toggle(
            "Use bundled sample dataset",
            value=bool(local_datasets),
            disabled=not bool(local_datasets),
            help="Use built-in lunar sample images so the app works immediately without uploading a file.",
        )
        if not use_sample:
            st.caption("Upload a lunar surface image (PNG/JPG) and enter its Sun Azimuth Angle.")

        st.divider()
        st.header("⚙️ Model & Settings")
        threshold = st.slider(
            "Decision Threshold (Rise ≥ Threshold)",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_THRESHOLD,
            step=0.01,
            help="Optimal OOF threshold found during validation: 0.520",
        )
        show_folds = st.checkbox("Show per-fold probabilities", value=True)

        st.divider()
        try:
            models, device = load_ensemble()
            st.success(f"Loaded **{len(models)}** folds on `{device.upper()}`")
        except Exception as exc:
            st.error(f"Model load failed: {exc}")
            st.stop()

        st.divider()
        st.markdown(
            "**How Physics Normalization Works**\n"
            "1. Pad image edges (`BORDER_REFLECT`, 60 px)\n"
            "2. Rotate by `-sun_azimuth_angle`\n"
            "3. Center-crop `180×180` & resize to `224×224`"
        )

    img_gray = None
    angle = 180.0
    true_label = None
    image_name = "Uploaded Image"

    if not use_sample:
        col_u1, col_u2 = st.columns([2, 1])
        with col_u1:
            uploaded = st.file_uploader(
                "Upload a lunar surface image (PNG / JPG)",
                type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            )
        with col_u2:
            angle = st.number_input(
                "Sun Azimuth Angle (degrees)",
                min_value=0.0,
                max_value=360.0,
                value=180.0,
                step=1.0,
                help="Illumination angle from metadata (0°–360°).",
            )

        if uploaded is not None:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            img_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            image_name = uploaded.name
    else:
        col_s0, col_s1, col_s2 = st.columns([1.2, 1.8, 1])
        with col_s0:
            ds_name = st.selectbox("Dataset Split", list(local_datasets.keys()))
        df, img_dir = local_datasets[ds_name]

        with col_s1:
            selected_id = st.selectbox(
                f"Select Image ({len(df)} available)",
                df["image_id"].tolist(),
                index=0,
            )
        row = df.loc[df["image_id"] == selected_id].iloc[0]
        image_name = str(row["image_id"])
        angle = float(row["sun_azimuth_angle"])
        if "label" in row and pd.notna(row["label"]):
            true_label = int(row["label"])

        with col_s2:
            st.metric("Sun Azimuth Angle", f"{angle:.2f}°")

        img_path = img_dir / image_name
        if img_path.exists():
            img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        else:
            st.warning(f"Image file not found: `{img_path}`")

    if img_gray is None:
        st.info("Upload a lunar surface image above to run classification.")
        return

    norm_gray = physics_normalize_image(img_gray, angle)
    prob_rise, fold_probs = predict_single(models, device, norm_gray, angle)

    pred_class = 1 if prob_rise >= threshold else 0
    pred_label = "Rise (Mound)" if pred_class == 1 else "Depth (Crater)"
    confidence = prob_rise if pred_class == 1 else (1.0 - prob_rise)

    st.divider()
    col_img1, col_img2, col_res = st.columns([1, 1, 1.2])

    with col_img1:
        st.subheader("Original Image")
        st.image(img_gray, caption=f"{image_name} (Azimuth: {angle:.2f}°)", use_container_width=True)

    with col_img2:
        st.subheader("Physics-Normalized")
        st.image(
            norm_gray,
            caption=f"Rotated by {-angle:.2f}° (224×224)",
            use_container_width=True,
        )

    with col_res:
        st.subheader("Prediction")
        if pred_class == 1:
            st.success(f"### ⛰️ {pred_label}")
        else:
            st.info(f"### 🕳️ {pred_label}")

        m1, m2 = st.columns(2)
        m1.metric("P(Rise / Mound)", f"{prob_rise:.2%}")
        m2.metric("Class Confidence", f"{confidence:.2%}")

        st.progress(min(max(prob_rise, 0.0), 1.0), text=f"Ensemble Score: {prob_rise:.4f} (Threshold: {threshold:.3f})")

        if true_label is not None:
            gt_text = "Rise (Mound)" if true_label == 1 else "Depth (Crater)"
            match = "✅ Correct" if pred_class == true_label else "❌ Incorrect"
            st.write(f"**Ground Truth:** `{gt_text}` — {match}")

        if show_folds:
            st.markdown("**Per-Fold Probabilities**")
            fold_df = pd.DataFrame(
                {
                    "Fold": list(fold_probs.keys()),
                    "P(Rise)": [round(v, 4) for v in fold_probs.values()],
                }
            )
            st.dataframe(fold_df, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
