import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_prodial_dims(
    in_features: int,
    out_features: int,
    r_b: int,
    r_eps: int,
    adaptive: bool = True,
) -> tuple[int, int]:
    """
    Menentukan (r_b, r_eps) yang valid untuk setiap dimensi Linear.
    - Untuk layer besar (mis. DWT-Mamba d=256/512 dengan r_b=128, r_eps=32),
      hasilnya 100% identik dengan nilai konfigurasi.
    - Untuk layer multi-skala lebih kecil (mis. GL-Mamba UNet d=32/64/128),
      r_b diturunkan ke pembagi terbesar <= min(r_b, in_features // 2) agar
      block_size >= 2, dan r_eps dibatasi <= min(in_features, out_features) // 4
      agar tetap parameter-efficient (tidak overparameterized).
    """
    if not adaptive:
        if in_features % r_b != 0:
            raise ValueError(
                f"❌ in_features ({in_features}) harus habis dibagi r_b ({r_b})!"
            )
        return r_b, r_eps

    max_r_b = max(1, in_features // 2)
    eff_r_b = min(r_b, max_r_b)
    while eff_r_b > 1 and (in_features % eff_r_b != 0):
        eff_r_b -= 1

    max_r_eps = max(1, min(in_features, out_features) // 4)
    eff_r_eps = min(r_eps, max_r_eps)
    return eff_r_b, eff_r_eps


class ProDiaLLinear(nn.Module):
    """
    ProDiaL Layer - High-Performance & Ultra-Low Memory Overhead Version.
    Paper: "Parameter Efficient Mamba Tuning via Projector-targeted Diagonal-centric
            Linear Transformation" (KAIST, 2025).
    """

    def __init__(
        self,
        original_linear: nn.Linear,
        r_b: int = 16,
        r_eps: int = 8,
        adaptive: bool = True,
    ):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

        eff_r_b, eff_r_eps = resolve_prodial_dims(
            self.in_features, self.out_features, r_b=r_b, r_eps=r_eps, adaptive=adaptive
        )
        self.r_b = eff_r_b
        self.r_eps = eff_r_eps

        # 1. Freeze layer linear asli
        self.original_linear = original_linear
        for param in self.original_linear.parameters():
            param.requires_grad = False

        if self.in_features % self.r_b != 0:
            raise ValueError(
                f"❌ in_features ({self.in_features}) harus habis dibagi r_b ({self.r_b})!"
            )
        self.block_size = self.in_features // self.r_b

        target_device = original_linear.weight.device
        target_dtype = original_linear.weight.dtype

        # 2. Block-Diagonal Parameter [r_b, block_size, block_size]
        self.D_blocks = nn.Parameter(
            torch.eye(self.block_size, device=target_device, dtype=target_dtype)
            .unsqueeze(0)
            .repeat(self.r_b, 1, 1)
        )

        # 3. Scaling Factor s [out_features]
        self.s = nn.Parameter(
            torch.ones(self.out_features, device=target_device, dtype=target_dtype)
        )

        # 4. Off-Diagonal LoRA Parameters
        self.A_eps = nn.Parameter(
            torch.empty(
                self.r_eps, self.in_features, device=target_device, dtype=target_dtype
            )
        )
        self.B_eps = nn.Parameter(
            torch.zeros(
                self.out_features, self.r_eps, device=target_device, dtype=target_dtype
            )
        )

        nn.init.kaiming_uniform_(self.A_eps, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        """
        Rekonstruksi W' = s * (W @ D_b) + B_eps @ A_eps TANPA torch.block_diag.
        Sangat cepat dan hemat VRAM!
        """
        W = self.original_linear.weight  # [out_features, in_features]

        # Reshape W ke bentuk blok [out_features, r_b, block_size]
        W_reshaped = W.view(self.out_features, self.r_b, self.block_size)

        # Perkalian blok W x D_blocks secara paralel tanpa membuat matriks nol penuh
        W_Db = torch.einsum("o r k, r k m -> o r m", W_reshaped, self.D_blocks).reshape(
            self.out_features, self.in_features
        )

        # Scaling + Off-diagonal LoRA
        scaled_W = self.s.unsqueeze(1) * W_Db
        eps = torch.matmul(self.B_eps, self.A_eps)

        return scaled_W + eps

    @property
    def bias(self):
        return self.original_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape

        # A. Block-Diagonal Multiplication via Reshape + Einsum
        x_reshaped = x.reshape(-1, self.r_b, self.block_size)
        x_trans = torch.einsum("b r k, r m k -> b r m", x_reshaped, self.D_blocks).reshape(
            orig_shape
        )

        # B. Base Linear Forward
        base_out = F.linear(x_trans, self.original_linear.weight, bias=None)

        # C. Channel Scaling
        scaled_out = base_out * self.s

        # D. Off-Diagonal LoRA Forward
        lora_out = F.linear(F.linear(x, self.A_eps), self.B_eps)

        # E. Final Output
        out = scaled_out + lora_out
        if self.original_linear.bias is not None:
            out = out + self.original_linear.bias

        return out

    def merge_weights(self) -> None:
        """
        Menggabungkan W' langsung ke layer linear asli untuk fase inferensi.
        """
        self.original_linear.weight.data = self.weight.data
        self.original_linear.weight.requires_grad = True


def apply_prodial_to_model(
    model: nn.Module,
    target_modules: list = None,  # type: ignore
    r_b: int = 16,
    r_eps: int = 8,
    adaptive: bool = True,
    freeze_base: bool = True,
    verbose: bool = True,
) -> nn.Module:
    """
    Injektor otomatis ProDiaL ke layer-layer linear target dalam model.
    """
    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False

    if target_modules is None:
        target_modules = [
            "in_proj",
            "out_proj",
            "proj_fused",
            "proj_latent",
            "classifier",
        ]

    injected_count = 0
    adapted_layers = 0

    def _inject_recursive(module_to_check):
        nonlocal injected_count, adapted_layers
        for name, child in module_to_check.named_children():
            if isinstance(child, nn.Linear) and any(
                target in name for target in target_modules
            ):
                try:
                    prodial_layer = ProDiaLLinear(
                        child, r_b=r_b, r_eps=r_eps, adaptive=adaptive
                    )
                    setattr(module_to_check, name, prodial_layer)
                    injected_count += 1
                    if prodial_layer.r_b != r_b or prodial_layer.r_eps != r_eps:
                        adapted_layers += 1
                except ValueError as e:
                    print(f"  ⚠️ [ProDiaL Skipped] {name}: {e}")
            else:
                _inject_recursive(child)

    _inject_recursive(model)
    if verbose:
        adapt_note = f" ({adapted_layers} auto-adapted)" if adapted_layers > 0 else ""
        print(f"✅ Total {injected_count} layer Linear berhasil disuntik ProDiaL{adapt_note}!")
    return model


def merge_prodial_weights(model: nn.Module) -> nn.Module:
    """
    Menggabungkan seluruh layer ProDiaL kembali ke modul linear standar.
    """
    for name, module in model.named_children():
        if isinstance(module, ProDiaLLinear):
            module.merge_weights()
            setattr(model, name, module.original_linear)
        else:
            merge_prodial_weights(module)
    return model
