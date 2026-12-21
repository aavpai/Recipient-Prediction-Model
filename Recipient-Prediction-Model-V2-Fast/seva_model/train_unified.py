from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from .calendar import infer_core_calendar, load_overrides
from .config import load_config
from .features import build_training_panel, FEATURES
from .io import load_visits_chunked
from .modeling import fit_operational_model
from .new_recipients import (
    build_new_recipient_panel, add_new_recipient_features,
    fit_new_recipient_model, DRIVE_FEATURES,
)


def train_unified(data_path: str, config_path: str, overrides_path: str | None, output_path: str):
    visits = load_visits_chunked(data_path)
    config = load_config(config_path)
    overrides = load_overrides(overrides_path) if overrides_path else None
    calendar = infer_core_calendar(visits, config, overrides)

    returning_panel = build_training_panel(visits, calendar)
    returning_model = fit_operational_model(returning_panel)

    new_panel = build_new_recipient_panel(visits, calendar)
    new_features = add_new_recipient_features(new_panel)
    new_model = fit_new_recipient_model(new_features)

    bundle = {
        "model_version": "unified-v1",
        "trained_through": str(max(visits["date"])),
        "calendar_through": str(max(calendar["date"])),
        "returning_model": returning_model,
        "returning_features": FEATURES,
        "new_recipient_model": new_model,
        "new_recipient_model_kind": "ridge",
        "new_recipient_model_params": {"alpha": 20.0},
        "new_recipient_features": DRIVE_FEATURES,
        "new_recipient_definition": (
            "First observed in the available export on a core distribution date; "
            "not guaranteed first-ever Seva attendance."
        ),
        "training_summary": {
            "deduplicated_visits": int(len(visits)),
            "unique_guest_ids": int(visits["guest_id"].nunique()),
            "core_drives": int(len(calendar)),
            "returning_recipient_drive_rows": int(len(returning_panel)),
            "new_recipient_drive_rows": int(len(new_panel)),
            "new_recipient_total": int(new_panel["new_recipients"].sum()),
        },
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    return bundle["training_summary"] | {
        "trained_through": bundle["trained_through"], "output": output_path
    }


def main():
    parser = argparse.ArgumentParser(description="Train the combined Seva attendance model.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", default="config/drive_calendar.yaml")
    parser.add_argument("--calendar-overrides", default=None)
    parser.add_argument("--output", default="models/seva_unified_model.joblib")
    args = parser.parse_args()
    print(json.dumps(train_unified(
        args.data, args.config, args.calendar_overrides, args.output
    ), indent=2))


if __name__ == "__main__":
    main()
