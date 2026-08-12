import importlib
import pkgutil


def _auto_import_operators():
    """
    Recursively import all modules under operators.* and prompts.* in this package.
    As long as a module is imported, any @OPERATOR_REGISTRY.register() or
    @PROMPT_REGISTRY.register() inside it will be executed automatically.

    Unlike the main DataFlow repository (which uses a lazy loader to avoid pulling
    in mutually exclusive dependencies), an extension package loads eagerly: a bare
    `import dataflow_speech_quality` is enough to make every operator available.
    """
    for sub_pkg_name in ("operators", "prompts"):
        base_pkg_name = f"{__name__}.{sub_pkg_name}"
        try:
            sub_pkg = importlib.import_module(base_pkg_name)
        except ImportError:
            # The directory may not exist yet; skip it silently.
            continue

        for _, module_name, _ in pkgutil.walk_packages(
            sub_pkg.__path__, sub_pkg.__name__ + "."
        ):
            importlib.import_module(module_name)


# Importing this package is all it takes to register everything it provides.
_auto_import_operators()


def main():
    _auto_import_operators()


__all__ = ["main"]
