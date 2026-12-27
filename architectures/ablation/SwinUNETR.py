from typing import Sequence

import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR as MonaiSwinUNETR


class SwinUNETR(nn.Module):
    """
    Wrapper 2D SwinUNETR (MONAI, from scratch) untuk integrasi penuh ke pipeline
    segmentasi, mengikuti kontrak StandardUNet dan SwinUMamba.

    Catatan kompatibilitas MONAI >= 1.5/1.6:
    Argumen `img_size` sudah dihapus dari monai.networks.nets.SwinUNETR; validasi
    kelipatan `patch_size ** 5` (32 untuk patch_size=2) dilakukan di forward().

    Input : [B, in_channels, H, W] (224x224 valid karena 224 % 32 == 0)
    Output: logit mentah [B, num_classes, H, W] (tanpa Sigmoid/Softmax).
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        feature_size: int = 48,
        depths: Sequence[int] = (2, 2, 2, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        patch_size: int = 2,
        window_size: int = 7,
        norm_name: str = "instance",
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        dropout_path_rate: float = 0.0,
        normalize: bool = True,
        use_checkpoint: bool = False,
        spatial_dims: int = 2,
        downsample: str = "merging",
        use_v2: bool = False,
    ):
        super().__init__()

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.feature_size = int(feature_size)
        self.patch_size = int(patch_size)
        self.min_divisor = self.patch_size ** 5  # 32 untuk patch_size=2

        self.model = MonaiSwinUNETR(
            in_channels=self.in_channels,
            out_channels=self.num_classes,
            patch_size=self.patch_size,
            depths=tuple(int(d) for d in depths),
            num_heads=tuple(int(h) for h in num_heads),
            window_size=window_size,
            feature_size=self.feature_size,
            norm_name=norm_name,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            dropout_path_rate=dropout_path_rate,
            normalize=normalize,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
            downsample=downsample,
            use_v2=use_v2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        if (h % self.min_divisor != 0) or (w % self.min_divisor != 0):
            raise ValueError(
                f"Dimensi input ({h}x{w}) harus habis dibagi {self.min_divisor} "
                f"untuk SwinUNETR (patch_size={self.patch_size})."
            )
        # Kontigu agar aman terhadap operasi view/rearrange saat train.py memakai channels_last
        return self.model(x.contiguous())


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 65)
    print(f"🧪 VERIFIKASI SwinUNETR (MONAI 2D - From Scratch) | Device: {device}")
    print("=" * 65)

    model = SwinUNETR(
        in_channels=1,
        num_classes=2,
        feature_size=48,
        spatial_dims=2,
    ).to(device)

    if device == "cuda":
        model = model.to(memory_format=torch.channels_last)
        dummy = torch.randn(2, 1, 224, 224, device=device).to(
            memory_format=torch.channels_last
        )
    else:
        dummy = torch.randn(2, 1, 224, 224, device=device)

    model.eval()
    with torch.no_grad():
        if device == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(dummy)
        else:
            out = model(dummy)

    assert out.shape == (2, 2, 224, 224), f"Output shape tidak sesuai: {tuple(out.shape)}"

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    encoder_params = sum(p.numel() for p in model.model.swinViT.parameters())
    other_params = total_params - encoder_params

    print("\n✅ Forward Pass SwinUNETR Berhasil!")
    print(f" ├─ Input Shape              : {tuple(dummy.shape)}")
    print(f" ├─ Output Shape             : {tuple(out.shape)} (Expected: (2, 2, 224, 224))")
    print(f" ├─ Swin Transformer (ViT)   : {encoder_params:,}")
    print(f" ├─ CNN Enc / Skip / Decoder : {other_params:,}")
    print(f" ├─ Total Parameters         : {total_params:,}")
    print(f" └─ Trainable Parameters     : {trainable_params:,}")
