"""Stage 2: Pretrained SSCD copy-detection embedding extractor with documented fallback."""

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

import config

logger = logging.getLogger(__name__)


class _ResNet50GeMFallback(nn.Module):
    """Documented fallback when SSCD TorchScript weights are unavailable.

    Uses torchvision ResNet-50 backbone with GeM pooling (p=3) + deterministic
    orthogonal 2048->512 projection, L2-normalized.
    """

    def __init__(self, weights_available: bool = True) -> None:
        super().__init__()
        if weights_available:
            backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        else:
            backbone = models.resnet50(weights=None)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.p = 3.0
        # Fixed orthogonal projection seeded deterministically for reproducibility
        rng = np.random.default_rng(config.RANDOM_SEED)
        proj = rng.standard_normal((2048, config.EMBEDDING_DIM)).astype(np.float32)
        q, _ = np.linalg.qr(proj)
        self.register_buffer("proj", torch.from_numpy(q[:, : config.EMBEDDING_DIM].copy()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        # Generalized Mean Pooling
        feat = feat.clamp(min=1e-6).pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)
        emb = feat @ self.proj
        return F.normalize(emb, p=2, dim=1)


class EmbeddingExtractor:
    """512-dimensional L2-normalized copy-detection embedding extractor."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: Optional[str] = None,
        allow_fallback: bool = True,
    ) -> None:
        self.model_path = Path(model_path or (config.MODELS_DIR / config.SSCD_MODEL_FILENAME))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dim = config.EMBEDDING_DIM
        self.is_sscd = False
        self.model_name = "uninitialized"
        self.fallback_reason: Optional[str] = None

        self.transform = transforms.Compose(
            [
                transforms.Resize((config.EMBEDDING_INPUT_SIZE, config.EMBEDDING_INPUT_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        self.model = self._load_model(allow_fallback=allow_fallback)
        self.model.eval()
        self.model.to(self.device)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

    def _load_model(self, allow_fallback: bool) -> nn.Module:
        if self.model_path.exists():
            try:
                loaded = torch.jit.load(str(self.model_path), map_location=self.device)
                # Verify 512-dim output on dummy tensor
                with torch.no_grad():
                    dummy = torch.zeros(1, 3, config.EMBEDDING_INPUT_SIZE, config.EMBEDDING_INPUT_SIZE, device=self.device)
                    out = loaded(dummy)
                    if out.ndim == 2 and out.shape[1] == self.dim:
                        self.is_sscd = True
                        self.model_name = "sscd_disc_mixup"
                        return loaded
                    self.fallback_reason = f"Unexpected SSCD output shape {tuple(out.shape)}"
            except Exception as exc:
                self.fallback_reason = f"Failed to load SSCD TorchScript checkpoint: {exc}"
        else:
            self.fallback_reason = f"SSCD checkpoint not found at {self.model_path}"

        if not allow_fallback:
            raise RuntimeError(self.fallback_reason or "SSCD model unavailable")

        logger.warning("Using documented fallback embedder: %s", self.fallback_reason)
        try:
            fallback = _ResNet50GeMFallback(weights_available=True)
            self.model_name = "resnet50_gem_512_fallback"
            return fallback
        except Exception as exc:
            logger.warning("ImageNet ResNet-50 weights unavailable (%s); using unpretrained fallback.", exc)
            self.fallback_reason = f"{self.fallback_reason}; ImageNet weights unavailable: {exc}"
            fallback = _ResNet50GeMFallback(weights_available=False)
            self.model_name = "resnet50_unpretrained_512_fallback"
            return fallback

    def _to_pil(self, image: Union[str, Path, Image.Image]) -> Image.Image:
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                return img.convert("RGB")
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        raise TypeError(f"Unsupported image type: {type(image)}")

    def extract_embedding(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        """Extract a single L2-normalized 512-d float32 embedding."""
        return self.extract_batch([image])[0]

    def extract_batch(self, images: Sequence[Union[str, Path, Image.Image]], batch_size: int = 16) -> np.ndarray:
        """Extract L2-normalized 512-d float32 embeddings for a sequence of images."""
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)

        tensors = [self.transform(self._to_pil(img)) for img in images]
        outputs: List[np.ndarray] = []

        with torch.inference_mode():
            for i in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[i : i + batch_size]).to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                    emb = self.model(batch)
                emb = F.normalize(emb.float(), p=2, dim=1)
                outputs.append(emb.detach().cpu().numpy().astype(np.float32))

        return np.vstack(outputs)


_GLOBAL_EXTRACTOR: Optional[EmbeddingExtractor] = None


def get_embedding_extractor() -> EmbeddingExtractor:
    """Singleton accessor for the configured embedding extractor."""
    global _GLOBAL_EXTRACTOR
    if _GLOBAL_EXTRACTOR is None:
        _GLOBAL_EXTRACTOR = EmbeddingExtractor()
    return _GLOBAL_EXTRACTOR
