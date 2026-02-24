"""Supervisor-centric CHF multi-agent pipeline package."""


def main() -> None:
    """Run the CLI entrypoint lazily."""
    from .cli import main as _main

    _main()


__all__ = ["main"]
