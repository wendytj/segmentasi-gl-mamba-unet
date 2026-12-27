from .StandardUNet import StandardUNet

__all__ = ["StandardUNet", "SwinUMamba", "SwinUNETR"]


def __getattr__(name: str):
    if name == "SwinUMamba":
        from .SwinUMamba import SwinUMamba

        return SwinUMamba
    if name == "SwinUNETR":
        from .SwinUNETR import SwinUNETR

        return SwinUNETR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
