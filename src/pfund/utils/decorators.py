from collections.abc import Callable


def ray_method[F: Callable[..., object]](func: F) -> F:
    """Marker decorator indicating that a seemingly redundant method exists
    because Ray actors only support method calls, not direct attribute access."""
    return func
