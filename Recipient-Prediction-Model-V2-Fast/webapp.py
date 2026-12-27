from __future__ import annotations

from datetime import date, timedelta
from functools import wraps
from pathlib import Path
import hashlib
import hmac
import math
import os
import secrets
from time import perf_counter

import joblib
import numpy as np
from flask import Flask, abort, redirect, render_template, request, session, url_for
from flask_wtf.csrf import CSRFProtect

from seva_model import storage
from seva_model.calendar import future_drive_meta, infer_core_calendar, load_overrides
from seva_model.config import load_config
from seva_model.features import (
    FEATURES,
    build_future_scoring_frame,
    build_scoring_frame_from_states,
)
from seva_model.io import load_visits_chunked

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "drive_calendar.yaml"
MODEL_PATH = BASE_DIR / "models" / "seva_operational_model.joblib"

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_urlsafe(32)
app.config.update(
    MAX_CONTENT_LENGTH=100 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "true").lower() == "true",
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)
csrf = CSRFProtect(app)

APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
AUTH_READY = bool(APP_PASSWORD and os.environ.get("SECRET_KEY"))

CONFIG = load_config(CONFIG_PATH)
MODEL_BUNDLE = joblib.load(MODEL_PATH)
MODEL = MODEL_BUNDLE["gradient_boosting_model"]
MODEL_FEATURES = MODEL_BUNDLE.get("features", FEATURES)
TRAINED_THROUGH = MODEL_BUNDLE.get("trained_through", "2026-09-26")

# One-worker cache for the legacy cumulative-upload path. The file is hashed as
# a stream; it is never copied into a second large bytes object.
_CACHE: dict[str, object] = {
    "sha256": None,
    "visits": None,
    "calendar": None,
}


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not AUTH_READY:
            return render_template(
                "setup_required.html",
                missing_password=not bool(APP_PASSWORD),
                missing_secret=not bool(os.environ.get("SECRET_KEY")),
            ), 503
        if not session.get("authenticated"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def _drive_label(meta: dict) -> str:
    base = (
        "Drive 2 — TEFAP / extra food"
        if int(meta["position"]) == 2
        else "Drive 1 — Regular distribution"
    )
    specials = [
        name.title()
        for name in ["toy", "backpack", "thanksgiving", "christmas"]
        if int(meta.get(name, 0))
    ]
    if specials:
        base += " + " + " + ".join(specials)
    return base


def _probability_buckets(probabilities: np.ndarray) -> list[dict]:
    cuts = [
        ("75–100%", probabilities >= 0.75),
        ("50–75%", (probabilities >= 0.50) & (probabilities < 0.75)),
        ("25–50%", (probabilities >= 0.25) & (probabilities < 0.50)),
        ("Under 25%", probabilities < 0.25),
    ]
    return [{"label": label, "count": int(mask.sum())} for label, mask in cuts]


def _hash_upload(file_storage) -> str:
    """Hash a seekable upload stream without copying the complete file into RAM."""
    stream = file_storage.stream
    stream.seek(0)
    if not stream.read(1):
        raise ValueError("The uploaded CSV is empty.")

    stream.seek(0)
    digest_builder = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest_builder.update(chunk)
    stream.seek(0)
    return digest_builder.hexdigest()


def _parse_upload(file_storage):
    """Parse the required CSV fields after streaming the file hash."""
    digest = _hash_upload(file_storage)
    visits = load_visits_chunked(file_storage.stream)
    if visits.empty:
        raise ValueError("The uploaded export contains no usable recipient visits.")
    return visits, digest


def _load_history(file_storage):
    digest_started = perf_counter()
    digest = _hash_upload(file_storage)
    if _CACHE["sha256"] == digest:
        app.logger.info("History cache hit; skipping CSV parse and calendar inference.")
        return _CACHE["visits"], _CACHE["calendar"]

    visits = load_visits_chunked(file_storage.stream)
    if visits.empty:
        raise ValueError("The uploaded export contains no usable recipient visits.")
    calendar = infer_core_calendar(visits, CONFIG)
    _CACHE.update({"sha256": digest, "visits": visits, "calendar": calendar})
    app.logger.info(
        "Cumulative history parsed: visits=%s core_drives=%s elapsed_seconds=%.2f",
        len(visits),
        len(calendar),
        perf_counter() - digest_started,
    )
    return visits, calendar


def _make_result(score, requested_date: date, meta: dict) -> dict:
    if score.empty:
        raise ValueError("No previously observed recipients are available to score.")

    missing = [feature for feature in MODEL_FEATURES if feature not in score.columns]
    if missing:
        raise ValueError(f"Scoring data is missing model features: {missing}")

    probabilities = MODEL.predict_proba(
        score[MODEL_FEATURES].astype(float).to_numpy()
    )[:, 1]
    score = score.copy()
    score["probability"] = probabilities
    score["expected_people_contribution"] = (
        score["probability"] * score["total_individuals"]
    )

    expected_households = float(probabilities.sum())
    expected_people = float(score["expected_people_contribution"].sum())
    variance = float(np.sum(probabilities * (1.0 - probabilities)))
    sd = math.sqrt(max(variance, 0.0))
    lo80 = max(0.0, expected_households - 1.2816 * sd)
    hi80 = expected_households + 1.2816 * sd

    specials = [
        name.title()
        for name in ["toy", "backpack", "thanksgiving", "christmas"]
        if int(meta.get(name, 0))
    ]

    return {
        "drive_date": requested_date.strftime("%B %d, %Y").replace(" 0", " "),
        "drive_date_iso": requested_date.isoformat(),
        "drive_label": _drive_label(meta),
        "predicted_returning_households": round(expected_households),
        "predicted_returning_households_exact": round(expected_households, 1),
        "interval_low": round(lo80),
        "interval_high": round(hi80),
        "predicted_people": round(expected_people),
        "known_recipients": int(len(score)),
        "active_180": int((score["days_since_last_any"] <= 180).sum()),
        "high_probability": int((probabilities >= 0.50).sum()),
        "buckets": _probability_buckets(probabilities),
        "mean_probability": round(float(probabilities.mean()) * 100, 1),
        "specials": specials,
        "trained_through": TRAINED_THROUGH,
    }


@app.route("/login", methods=["GET", "POST"])
def login():
    if not AUTH_READY:
        return render_template(
            "setup_required.html",
            missing_password=not bool(APP_PASSWORD),
            missing_secret=not bool(os.environ.get("SECRET_KEY")),
        ), 503
    if request.method == "GET":
        return render_template("login.html", error=None)

    supplied = request.form.get("password", "")
    if hmac.compare_digest(supplied, APP_PASSWORD):
        session.clear()
        session["authenticated"] = True
        session.permanent = True
        return redirect(url_for("home"))
    return render_template("login.html", error="That password was not correct."), 401


@app.get("/")
@login_required
def home():
    db_status = None
    db_error = None
    if storage.is_configured():
        try:
            db_status = storage.get_status()
        except Exception:
            app.logger.exception("Could not read persistent recipient history status.")
            db_error = "The database is configured but could not be reached."
    return render_template(
        "index.html",
        result=None,
        error=None,
        trained_through=TRAINED_THROUGH,
        database_configured=storage.is_configured(),
        db_status=db_status,
        db_error=db_error,
    )


@app.post("/logout")
@login_required
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.post("/initialize")
@login_required
def initialize():
    started = perf_counter()
    try:
        if not storage.is_configured():
            raise ValueError("Persistent storage is not configured. Add DATABASE_URL in Render first.")
        upload = request.files.get("data_file")
        if upload is None or not upload.filename:
            raise ValueError("Choose the cumulative/lifetime Guest Visit CSV.")
        if not upload.filename.lower().endswith(".csv"):
            raise ValueError("The uploaded file must be a CSV export.")

        visits, digest = _parse_upload(upload)
        calendar = infer_core_calendar(visits, CONFIG)
        summary = storage.initialize_history(visits, calendar, digest)
        app.logger.info(
            "Lifetime history initialized: recipients=%s visits=%s core_drives=%s elapsed_seconds=%.2f",
            summary["recipients"], summary["visits"], summary["core_drives"],
            perf_counter() - started,
        )
        return redirect(url_for("home"))
    except Exception as exc:
        app.logger.exception("Lifetime initialization failed.")
        return _render_home_error(str(exc)), 400


@app.post("/update")
@login_required
def update():
    started = perf_counter()
    try:
        if not storage.is_configured():
            raise ValueError("Persistent storage is not configured. Add DATABASE_URL in Render first.")
        upload = request.files.get("data_file")
        if upload is None or not upload.filename:
            raise ValueError("Choose the CSV for the latest completed drive.")
        if not upload.filename.lower().endswith(".csv"):
            raise ValueError("The uploaded file must be a CSV export.")

        drive_date = date.fromisoformat(request.form.get("drive_date", ""))
        position = int(request.form.get("drive_position", "0"))
        if position not in (1, 2):
            raise ValueError("Choose Drive 1 or Drive 2.")

        visits, digest = _parse_upload(upload)
        if visits["date"].nunique() != 1 or visits["date"].iloc[0] != drive_date:
            raise ValueError("Every row in the uploaded file must match the selected drive date.")

        meta = future_drive_meta(drive_date, position, CONFIG)
        summary = storage.apply_drive(visits, meta, digest)
        app.logger.info(
            "Incremental drive imported: date=%s position=%s attendees=%s elapsed_seconds=%.2f",
            drive_date.isoformat(), position, summary["attendees"], perf_counter() - started,
        )
        return redirect(url_for("candidate_v2_dashboard" if candidate_v2_enabled() else "home"))
    except Exception as exc:
        app.logger.exception("Incremental drive import failed.")
        return _render_home_error(str(exc)), 400


def _render_home_error(message: str):
    db_status = None
    db_error = None
    if storage.is_configured():
        try:
            db_status = storage.get_status()
        except Exception:
            db_error = "The database is configured but could not be reached."
    return render_template(
        "index.html",
        result=None,
        error=message,
        trained_through=TRAINED_THROUGH,
        database_configured=storage.is_configured(),
        db_status=db_status,
        db_error=db_error,
    )


@app.route("/forecast", methods=["GET", "POST"])
@login_required
def forecast():
    if request.method == "GET":
        return redirect(url_for("home"))
    request_started = perf_counter()
    try:
        requested_date = date.fromisoformat(request.form.get("drive_date", ""))
        position = int(request.form.get("drive_position", "0"))
        if position not in (1, 2):
            raise ValueError("Choose Drive 1 or Drive 2.")

        meta = future_drive_meta(requested_date, position, CONFIG)

        if storage.is_configured():
            state_rows, recent_counts, previous_core_date = storage.fetch_scoring_state(
                requested_date
            )
            score = build_scoring_frame_from_states(
                state_rows, recent_counts, meta, previous_core_date
            )
        else:
            upload = request.files.get("data_file")
            if upload is None or not upload.filename:
                raise ValueError(
                    "Upload the cumulative/lifetime Guest Visit CSV, or configure DATABASE_URL "
                    "to enable one-time initialization and incremental updates."
                )
            if not upload.filename.lower().endswith(".csv"):
                raise ValueError("The uploaded file must be a CSV export.")
            visits, calendar = _load_history(upload)
            latest_visit = max(visits["date"])
            if requested_date <= latest_visit:
                raise ValueError(
                    "The forecast date must be after the latest visit in the uploaded "
                    f"history ({latest_visit.isoformat()})."
                )
            score = build_future_scoring_frame(visits, calendar, meta)

        result = _make_result(score, requested_date, meta)
        app.logger.info(
            "Forecast complete: drive_date=%s position=%s recipients=%s elapsed_seconds=%.2f",
            requested_date.isoformat(), position, result["known_recipients"],
            perf_counter() - request_started,
        )
        db_status = storage.get_status() if storage.is_configured() else None
        return render_template(
            "index.html",
            result=result,
            error=None,
            trained_through=TRAINED_THROUGH,
            database_configured=storage.is_configured(),
            db_status=db_status,
            db_error=None,
        )
    except Exception as exc:
        app.logger.exception("Forecast request failed.")
        return _render_home_error(str(exc)), 400


def planning_enabled():
    return os.environ.get("SEVA_EXPERIMENTAL_PLANNING", "").lower() == "true"


@app.context_processor
def planning_navigation():
    return {"planning_enabled": planning_enabled(), "candidate_v2_enabled": candidate_v2_enabled()}


@app.route("/planning", methods=["GET", "POST"])
@login_required
def planning_dashboard():
    if not planning_enabled():
        abort(404)
    from seva_model import planning, planning_storage
    records, result, error = [], None, None
    configured = storage.is_configured()
    artifact = os.environ.get("SEVA_PLANNING_MODEL_PATH")
    if not configured or not artifact:
        return render_template("planning.html", records=records, result=None,
                               error="Planning requires private PostgreSQL and a trusted offline model artifact.",
                               ready=False, today=(planning.planning_today() + timedelta(days=1)).isoformat()), 503
    try:
        records = planning_storage.fetch_forecasts()
        if request.method == "POST":
            target = date.fromisoformat(request.form.get("drive_date", ""))
            position = int(request.form.get("drive_position", "0"))
            reserve = int(request.form.get("minimum_reserve", str(planning.MIN_RESERVE)))
            if target <= planning.planning_today() or position not in (1, 2):
                raise ValueError("Choose a future distribution date and valid position.")
            if reserve < planning.MIN_RESERVE or reserve > 10000:
                raise ValueError("Choose a reserve of at least 30 and no more than 10,000 households.")
            existing = next((r for r in records if r["drive_date"] == target), None)
            if existing:
                if existing["position"] != position:
                    raise ValueError("This date already has a recorded forecast for a different position.")
                result = existing["payload"]
            else:
                if request.form.get("confirmed_history") != "yes":
                    raise ValueError("Confirm the latest completed distribution has been imported.")
                overrides = load_overrides(os.environ.get("SEVA_PLANNING_CALENDAR_PATH") or
                                           BASE_DIR / "config" / "drive_calendar_overrides.csv")
                visits, calendar = planning_storage.read_planning_snapshot(CONFIG, overrides)
                bundle = planning.load_bundle(artifact)
                prospective = planning_storage.prospective_calibration(records, calendar)
                forecast = planning.forecast_planning(
                    bundle, visits, calendar, future_drive_meta(target, position, CONFIG),
                    prospective, reserve,
                )
                result = planning_storage.record_forecast(forecast, CONFIG, overrides)
                records = planning_storage.fetch_forecasts()
    except ValueError as exc:
        error = str(exc)
    except Exception:
        # Do not display database paths, credentials, or recipient-level errors.
        app.logger.error("Experimental planning request failed.")
        error = "Planning is unavailable. Check the private history and trusted model setup; the existing forecast is unchanged."
    return render_template("planning.html", records=list(reversed(records)), result=result,
                           metrics=planning.evaluation_metrics(records),
                           error=error, ready=True, today=(planning.planning_today() + timedelta(days=1)).isoformat()), (400 if error else 200)


def candidate_v2_enabled():
    return any(os.environ.get(k, "").lower() == "true" for k in ("SEVA_CANDIDATE_V2_ENABLED", "SEVA_CANDIDATE_V2_PREVIEW"))


def candidate_record_enabled():
    return os.environ.get("SEVA_CANDIDATE_V2_RECORD", "").lower() == "true"


@app.route("/candidate-v2", methods=["GET", "POST"])
@login_required
def candidate_v2_dashboard():
    """Authenticated candidate setup, preview and opt-in prospective ledger."""
    if not candidate_v2_enabled():
        abort(404)
    from seva_model import candidate_v2, candidate_storage, planning, planning_storage
    econ_path = os.environ.get("SEVA_V2_ECONOMICS_PATH") or BASE_DIR / "research" / "experiments" / "2026-12-25" / "orange_monthly_economics.csv"
    today = planning.planning_today()
    result, error, notice = None, None, None
    records, seed, status = [], None, {}
    recorded=False
    configured=storage.is_configured()
    try:
        if configured:
            status=storage.get_status()
            if status.get("initialized"):
                seed=candidate_storage.load_seed()
                records=candidate_storage.fetch_forecasts()
        if request.method == "POST":
            if not configured or not status.get("initialized"):
                raise ValueError("Initialize the authorized lifetime history first.")
            action=request.form.get("action", "preview")
            overrides=load_overrides(os.environ.get("SEVA_PLANNING_CALENDAR_PATH") or BASE_DIR / "config" / "drive_calendar_overrides.csv")
            if action=="setup":
                if seed is not None:raise ValueError("The candidate calibration is already installed.")
                uploaded=request.files.get("calibration_file")
                if uploaded is None or not uploaded.filename:raise ValueError("Choose the original private calibration CSV.")
                candidate_storage.install_seed(uploaded.stream.read(65537),CONFIG,overrides)
                seed=candidate_storage.load_seed()
                notice="Calibration installed. Candidate forecasting is ready."
            elif action in ("preview","record"):
                if seed is None:raise ValueError("Install the private calibration CSV first.")
                if action=="record" and not candidate_record_enabled():raise ValueError("Forecast recording is disabled on this instance.")
                if request.form.get("confirmed_history")!="yes":raise ValueError("Confirm that the latest completed distribution has been imported.")
                target=date.fromisoformat(request.form.get("drive_date", ""));position=int(request.form.get("drive_position","0"));reserve=int(request.form.get("minimum_reserve","30"))
                if not today<target<=today+timedelta(days=45) or position not in (1,2) or not 30<=reserve<=10000:raise ValueError("Select a future date within 45 days, valid drive position and reserve.")
                existing=next((r for r in records if r["drive_date"]==target),None)
                if action=="record" and existing:
                    if existing["position"]!=position:raise ValueError("A forecast with another position is already recorded for that date.")
                    result=existing["payload"];recorded=True;notice="Showing the original recorded forecast; it was not overwritten."
                else:
                    visits,calendar=planning_storage.read_planning_snapshot(CONFIG,overrides)
                    econ=candidate_v2.read_economics(econ_path)
                    prospective=candidate_storage.prospective_rows(records,calendar)
                    result=candidate_v2.forecast_candidate(visits,calendar,future_drive_meta(target,position,CONFIG),econ,seed,today,reserve,prospective)
                    if action=="record":
                        result=candidate_storage.record_forecast(result,CONFIG,overrides)
                        records=candidate_storage.fetch_forecasts();recorded=True;notice="Forecast recorded before the distribution; actual attendance will appear after import."
            else:raise ValueError("Unknown candidate action.")
    except ValueError as exc:
        # Only fixed, approved messages may be returned from request parsing;
        # data-library exceptions may include private paths or values.
        known={"Initialize the authorized lifetime history first.","The candidate calibration is already installed.","Choose the original private calibration CSV.","Use the original, unedited candidate v2 calibration CSV.","Install the private calibration CSV first.","Forecast recording is disabled on this instance.","Confirm that the latest completed distribution has been imported.","Select a future date within 45 days, valid drive position and reserve.","A forecast with another position is already recorded for that date."}
        error=str(exc) if str(exc) in known else "Candidate request could not be completed. Verify the confirmed calendar, imported history through the Christmas drive, original calibration CSV, selected date and public economic release file. No existing forecast was overwritten."
    except Exception:
        app.logger.error("Candidate dashboard request failed.")
        error="Candidate service unavailable. Check the private database configuration."
    return render_template("candidate_v2.html",ready=bool(status.get("initialized") and seed is not None),configured=configured,initialized=status.get("initialized",False),result=result,error=error,notice=notice,record_enabled=candidate_record_enabled(),recorded=recorded,records=list(reversed(records)),metrics=candidate_storage.metrics(records),latest=status.get("latest_core_drive"),min_date=(today+timedelta(days=1)).isoformat(),max_date=(today+timedelta(days=45)).isoformat()), (400 if error else 200)


@app.errorhandler(413)
def too_large(_exc):
    return _render_home_error(
        "That CSV is larger than the 100 MB upload limit. Export only the required Guest Visit columns if possible."
    ), 413


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": "incremental-postgres" if storage.is_configured() else "pretrained-fast-scoring",
        "model_trained_through": TRAINED_THROUGH,
    }


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
