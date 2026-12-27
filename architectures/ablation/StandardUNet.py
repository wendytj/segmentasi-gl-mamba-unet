from typing import Sequence, Tuple

import torch
import torch.nn as nn
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from dynamic_network_architectures.initialization.weight_init import InitWeights_He


class StandardUNet(nn.Module):
    """
    Wrapper Standard 2D U-Net (nnU-Net style PlainConvUNet) dari
    dynamic-network-architectures untuk integrasi penuh ke pipeline segmentasi.

    Input : [B, in_channels, H, W] (H, W habis dibagi 2^(n_stages-1); 16 untuk 5 stage, 224x224 valid)
    Output: logit mentah [B, num_classes, H, W] (tanpa Sigmoid/Softmax),
            identik dengan GLMambaUNet dan HybridDWTGLMambaUNet.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        features_per_stage: Sequence[int] = (32, 64, 128, 256, 512),
        n_conv_per_stage: Sequence[int] | None = None,
        n_conv_per_stage_decoder: Sequence[int] | None = None,
        neg_slope: float = 1e-2,
    ):
        super().__init__()

        features: Tuple[int, ...] = tuple(int(f) for f in features_per_stage)
        n_stages = len(features)
        if n_stages < 2:
            raise ValueError(
                f"features_per_stage minimal memiliki 2 stage, diterima: {n_stages}"
            )

        if n_conv_per_stage is None:
            enc_convs = tuple([2] * n_stages)
        else:
            enc_convs = tuple(int(c) for c in n_conv_per_stage)
            if len(enc_convs) != n_stages:
                raise ValueError(
                    f"Panjang n_conv_per_stage ({len(enc_convs)}) harus sama "
                    f"dengan n_stages ({n_stages})."
                )

        if n_conv_per_stage_decoder is None:
            dec_convs = tuple([2] * (n_stages - 1))
        else:
            dec_convs = tuple(int(c) for c in n_conv_per_stage_decoder)
            if len(dec_convs) != n_stages - 1:
                raise ValueError(
                    f"Panjang n_conv_per_stage_decoder ({len(dec_convs)}) harus "
                    f"sama dengan n_stages - 1 ({n_stages - 1})."
                )

        self.n_stages = n_stages
        self.min_divisor = 2 ** (n_stages - 1)  # 16 untuk 5 stage (224 % 16 == 0)
        self.in_channels = in_channels
        self.num_classes = num_classes

        kernel_sizes = tuple([3] * n_stages)
        strides = tuple([1] + [2] * (n_stages - 1))

        self.unet = PlainConvUNet(
            input_channels=in_channels,
            n_stages=n_stages,
            features_per_stage=list(features),
            conv_op=nn.Conv2d,
            kernel_sizes=list(kernel_sizes),
            strides=list(strides),
            n_conv_per_stage=list(enc_convs),
            num_classes=num_classes,
            n_conv_per_stage_decoder=list(dec_convs),
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"negative_slope": neg_slope, "inplace": True},
            deep_supervision=False,
            nonlin_first=False,
        )

        # Inisialisasi He/Kaiming disesuaikan dengan negative slope LeakyReLU
        self.unet.apply(InitWeights_He(neg_slope=neg_slope))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        if (h % self.min_divisor != 0) or (w % self.min_divisor != 0):
            raise ValueError(
                f"Dimensi input ({h}x{w}) harus habis dibagi {self.min_divisor} "
                f"untuk StandardUNet {self.n_stages} stage."
            )
        return self.unet(x)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = StandardUNet(in_channels=1, num_classes=2).to(device)
    if device == "cuda":
        model = model.to(memory_format=torch.channels_last)
        dummy = torch.randn(2, 1, 224, 224, device=device).to(
            memory_format=torch.channels_last
        )
    else:
        dummy = torch.randn(2, 1, 224, 224, device=device)

    out = model(dummy)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Input : {tuple(dummy.shape)}")
    print(f"Output: {tuple(out.shape)} (expected: (2, 2, 224, 224))")
    print(f"Params: {total_params:,}")
