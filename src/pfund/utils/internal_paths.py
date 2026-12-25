import os


def get_internal_paths() -> tuple[str, str]:
    """The folders of pfund and pfund_kit, for warnings.warn(skip_file_prefixes=...) to point at the user's code."""
    import pfund_kit

    # pfund/utils/internal_paths.py -> pfund/, without importing pfund itself (an import cycle)
    pfund_path = os.path.dirname(os.path.dirname(__file__))
    return pfund_path, os.path.dirname(pfund_kit.__file__)
