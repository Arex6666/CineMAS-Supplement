"""CineMAS API workflow entry point and reusable training interfaces."""

from cinemas_ppo.training import create_trainer, update_from_segments


if __name__ == "__main__":
    from cinemas_ppo.cli import main
    raise SystemExit(main())
