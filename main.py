"""Unified CLI entry point for Delhivery Delay Prediction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly via `python main.py` without editable install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with subcommands for each workflow stage."""
    parser = argparse.ArgumentParser(
        prog="delhivery-delay",
        description="OOP Last-Mile Delivery Delay Prediction Pipeline & API",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", help="Generate synthetic hubs, raw shipments, and new shipments")
    sub.add_parser("train", help="Run EDA, regression, classification, clustering, and packaging")
    sub.add_parser("predict", help="Score new_shipments.csv and output recommended actions")
    sub.add_parser("run-all", help="Generate data, train all models, package, and score")

    serve_parser = sub.add_parser("serve", help="Start the REST HTTP prediction server")
    serve_parser.add_argument("--host", default=None, help="Bind host override")
    serve_parser.add_argument("--port", type=int, default=None, help="Bind port override")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, configure logging, and execute the requested command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        from delhivery_delay.api.server import DelayAPIServer
        from delhivery_delay.config.settings import AppSettings
        from delhivery_delay.core.exceptions import DelhiveryDelayError
        from delhivery_delay.core.logging import configure_logging, get_logger
        from delhivery_delay.inference.predictor import DelayPredictor
        from delhivery_delay.pipeline.orchestrator import DelayPredictionPipeline
    except ModuleNotFoundError as exc:
        print(
            f"Missing dependency ({exc.name}). Activate the project virtual environment "
            "(`.venv/bin/python`) or run `pip install -r requirements.txt`.",
            file=sys.stderr,
        )
        return 1

    settings = AppSettings.get_instance()
    configure_logging(settings.log_level, settings.log_format)
    logger = get_logger("cli")

    try:
        pipeline = DelayPredictionPipeline(settings)
        if args.command == "generate":
            hubs, raw, new = pipeline.generate_data()
            print(json.dumps({"hubs": len(hubs), "raw_shipments": len(raw), "new_shipments": len(new)}))
        elif args.command == "train":
            summary = pipeline.run_training()
            print(json.dumps(summary.to_dict(), indent=2))
        elif args.command == "predict":
            actions = DelayPredictor(settings).score_csv()
            print(actions["action"].value_counts().to_string())
        elif args.command == "run-all":
            summary = pipeline.run_all()
            print(json.dumps(summary.to_dict(), indent=2))
        elif args.command == "serve":
            if args.host or args.port:
                from dataclasses import replace

                api_cfg = replace(
                    settings.api,
                    host=args.host or settings.api.host,
                    port=args.port or settings.api.port,
                )
                settings = replace(settings, api=api_cfg)
            DelayAPIServer(settings).serve_forever()
        return 0
    except DelhiveryDelayError as exc:
        logger.error("Command failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
