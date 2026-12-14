"""CLCAE public API, imported lazily to keep config inspection lightweight."""

__all__ = ["CLCAE", "Inversion"]


def __getattr__(name):
    if name in __all__:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)
