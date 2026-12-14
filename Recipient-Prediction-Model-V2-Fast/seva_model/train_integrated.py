from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .calendar import infer_core_calendar, load_overrides
from .config import load_config
from .features import FEATURES, build_training_panel
from .integrated import fit_recency_weighted_return_model
from .io import load_visit_export
from .new_recipient import build_new_recipient_panel, export_json_model, fit_new_recipient_model


def train(
    data_path: str,
    config_path: str,
    calendar_path: str,
    anomaly_path: str,
    output_dir: str,
    half_life_days: int = 90,
    new_alpha: float = 0.1,
) -> dict:
    """Train candidate return and first-observed household models offline.

    The raw Guest Visit CSV is read locally in chunks. It is never uploaded to
    GitHub or copied into the repository.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    visits = load_visit_export(data_path, chunksize=5000)
    config = load_config(config_path)
    overrides = load_overrides(calendar_path) if calendar_path and Path(calendar_path).exists() else None
    calendar = infer_core_calendar(visits, config, overrides)
    anomalies = (
        pd.read_csv(anomaly_path)
        if anomaly_path and Path(anomaly_path).exists()
        else None
    )

    returning_panel = build_training_panel(visits, calendar)
    returning_model = fit_recency_weighted_return_model(
        returning_panel,
        half_life_days=half_life_days,
        anomaly_weights=anomalies,
    )
    new_panel = build_new_recipient_panel(visits, calendar, anomalies)
    new_model = fit_new_recipient_model(new_panel, alpha=new_alpha)

    trained_through = str(max(calendar["date"]))
    return_bundle = {
        "features": FEATURES,
        "gradient_boosting_model": returning_model,
        "trained_through": trained_through,
        "training_method": f"recency_weighted_half_life_{half_life_days}d",
        "target_definition": "Known recipient attends a specific upcoming core Seva drive",
    }
    return_path = output / "seva_operational_model_candidate.joblib"
    joblib.dump(return_bundle, return_path, compress=3)

    new_path = output / "seva_new_recipient_model.json"
    new_artifact = export_json_model(new_model, new_panel, new_path, alpha=new_alpha)
    manifest = {
        "trained_through": trained_through,
        "latest_visit": str(max(visits["date"])),
        "deduplicated_visits": int(len(visits)),
        "unique_guest_ids": int(visits["guest_id"].nunique()),
        "core_drives": int(len(calendar)),
        "returning_training_observations": int(len(returning_panel)),
        "returning_half_life_days": int(half_life_days),
        "new_recipient_training_drives": int(new_panel["eligible"].astype(bool).sum()),
        "new_recipient_alpha": float(new_alpha),
        "returning_artifact": return_path.name,
        "new_recipient_artifact": new_path.name,
        "new_recipient_target": new_artifact["target_definition"],
    }
    (output / "integrated_model_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Seva's integrated attendance model.")
    parser.add_argument("--data", required=True, help="Local path to cumulative Guest Visit CSV")
    parser.add_argument("--config", default="config/drive_calendar.yaml")
    parser.add_argument("--calendar", default="config/drive_calendar_overrides.csv")
    parser.add_argument("--anomalies", default="config/event_anomaly_weights.csv")
    parser.add_argument("--output-dir", default="models/candidate")
    parser.add_argument("--return-half-life-days", type=int, default=90)
    parser.add_argument("--new-alpha", type=float, default=0.1)
    args = parser.parse_args()
    result = train(
        args.data, args.config, args.calendar, args.anomalies,
        args.output_dir, args.return_half_life_days, args.new_alpha,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
