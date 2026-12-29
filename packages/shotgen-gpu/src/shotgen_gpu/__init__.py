from .config import PureNvidiaCompiler, configure_devito_device, detect_device
from .engine import AcousticWaveSolverWrapper, ReverseTimeMigration

__all__ = [
    "AcousticWaveSolverWrapper",
    "PureNvidiaCompiler",
    "ReverseTimeMigration",
    "configure_devito_device",
    "detect_device",
    "main",
]


def __getattr__(name: str):
    if name == "main":
        from .cli import main
        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
