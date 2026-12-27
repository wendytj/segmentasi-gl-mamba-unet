from .StandardUNet import StandardUNet

__all__ = ["StandardUNet", "SwinUMamba"]


def __getattr__(name: str):
    if name == "SwinUMamba":
        from .SwinUMamba import SwinUMamba

        return SwinUMamba
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
