from flask import Flask, jsonify, request, send_from_directory
from pathlib import Path
from typing import Any
from datetime import datetime

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(BASE_DIR))

# In-memory store of uploaded rows for quick filtering.
UPLOADED_ROWS: list[dict[str, Any]] = []
EXPECTED_KEYS = {"date", "store_id", "ap_number"}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _extract_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    df = _normalize_columns(df)
    # Rename columns to standard names
    rename_dict = {}
    for col in df.columns:
        col_lower = col.lower()
        if 'signal' in col_lower and 'strength' in col_lower and ('dbm' in col_lower or 'strength' in col_lower):
            rename_dict[col] = 'signal_strength_dbm'
        elif 'signal' in col_lower and 'status' in col_lower:
            rename_dict[col] = 'signal_status'
        elif 'store' in col_lower and 'id' in col_lower:
            rename_dict[col] = 'store_id'
        elif 'ap' in col_lower and ('number' in col_lower or 'num' in col_lower):
            rename_dict[col] = 'ap_number'
        elif 'date' in col_lower:
            rename_dict[col] = 'date'
    df.rename(columns=rename_dict, inplace=True)
    # Keep only rows that at least have the required filter columns.
    missing = EXPECTED_KEYS - set(df.columns)
    if missing:
        return []
    subset = df[
        [c for c in ("date", "time", "store_id", "ap_number", "ip_address", "signal_strength_dbm", "signal_status") if c in df.columns]
    ].fillna("")
    return subset.to_dict(orient="records")


def _parse_excel(file_storage) -> list[dict[str, Any]]:
    try:
        book = pd.read_excel(file_storage, sheet_name=None)
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    for sheet_df in book.values():
        rows.extend(_extract_rows(sheet_df))
    return rows


def _reload_uploaded_rows() -> None:
    """Rebuild in-memory rows from all files in uploads directory."""
    global UPLOADED_ROWS
    rows: list[dict[str, Any]] = []
    for file_path in sorted(UPLOAD_DIR.glob("*.xls*")):
        rows.extend(_parse_excel(file_path))
    UPLOADED_ROWS = rows


def _list_uploaded_files() -> list[str]:
    return sorted(p.name for p in UPLOAD_DIR.glob("*.xls*"))


def _purge_upload_dir() -> None:
    """Delete any previously uploaded Excel files to avoid stale state."""
    for file_path in UPLOAD_DIR.glob("*.xls*"):
        try:
            file_path.unlink()
        except Exception:
            continue
    _reload_uploaded_rows()


# Purge old uploads on startup to ensure a clean session.
_purge_upload_dir()


@app.route("/")
def index() -> object:
    """Serve the landing page."""
    return send_from_directory(app.static_folder, "index.html")


@app.post("/upload")
def upload_files() -> object:
    """Handle Excel file uploads and cache their rows."""
    if "files" not in request.files:
        return jsonify({"ok": False, "message": "No files part in request."}), 400

    files = request.files.getlist("files")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"ok": False, "message": "No files selected."}), 400

    saved = []
    added_rows: list[dict[str, Any]] = []
    for file in files:
        if not file.filename.lower().endswith((".xlsx", ".xls")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "message": f"Unsupported file type: {file.filename}",
                    }
                ),
                400,
            )
        dest = UPLOAD_DIR / file.filename
        file.save(dest)
        saved.append(file.filename)
        added_rows.extend(_parse_excel(dest))

    # Rebuild cache from disk to stay in sync with what's stored.
    _reload_uploaded_rows()

    # After uploading, process the data for predictions
    def process_predictions():
        from collections import defaultdict
        from statsmodels.tsa.arima.model import ARIMA

        # Group data by store_id and ap_number
        groups = defaultdict(list)
        for row in UPLOADED_ROWS:
            key = (row.get("store_id"), row.get("ap_number"))
            if row.get("date") and row.get("signal_strength_dbm"):
                try:
                    dt = pd.to_datetime(row["date"])
                    signal = float(row["signal_strength_dbm"])
                    groups[key].append((dt, signal))
                except:
                    pass

        predictions_list = []
        for (store, ap), data in groups.items():
            if len(data) < 2:
                continue  # Need at least 2 points for ARIMA
            data.sort(key=lambda x: x[0])
            signals = [s for _, s in data]
            try:
                model = ARIMA(signals, order=(1, 1, 1))
                model_fit = model.fit()
                forecast = model_fit.forecast(steps=1)[0]
                predicted_signal = round(forecast, 2)
                if predicted_signal < -70:  # Threshold for weak
                    status = "Weak"
                    predictions_list.append({
                        "store": store,
                        "ap": ap,
                        "predicted_signal": predicted_signal,
                        "status": status
                    })
            except Exception:
                pass

        return predictions_list

    predictions = process_predictions()

    return jsonify(
        {
            "ok": True,
            "saved": saved,
            "rows_added": len(added_rows),
            "uploads": _list_uploaded_files(),
            "predictions": predictions,
        }
    )


@app.get("/filter-options")
def filter_options() -> object:
    """Return available filter values from uploaded data."""
    if not UPLOADED_ROWS:
        return jsonify({"ok": True, "dates": [], "store_ids": [], "ap_numbers": []})

    dates = sorted({row.get("date", "") for row in UPLOADED_ROWS if row.get("date")})
    store_ids = sorted({row.get("store_id", "") for row in UPLOADED_ROWS if row.get("store_id")})
    ap_numbers = sorted({row.get("ap_number", "") for row in UPLOADED_ROWS if row.get("ap_number")})

    return jsonify(
        {
            "ok": True,
            "dates": ["All"] + dates,
            "store_ids": ["All"] + store_ids,
            "ap_numbers": ["All"] + ap_numbers,
        }
    )


@app.get("/filtered-data")
def filtered_data() -> object:
    """Return data filtered by optional query params."""
    if not UPLOADED_ROWS:
        return jsonify({"ok": True, "rows": []})

    def normalize_param(val: str | None) -> str | None:
        if val is None:
            return None
        val = val.strip()
        if not val or val.lower() == "all":
            return None
        return val

    date = normalize_param(request.args.get("date"))
    store_id = normalize_param(request.args.get("store_id"))
    ap_number = normalize_param(request.args.get("ap_number"))

    def matches(row: dict[str, Any]) -> bool:
        return (
            (not date or str(row.get("date", "")).strip() == date.strip())
            and (not store_id or str(row.get("store_id", "")).strip() == store_id.strip())
            and (not ap_number or str(row.get("ap_number", "")).strip() == ap_number.strip())
        )

    filtered = [row for row in UPLOADED_ROWS if matches(row)]
    # Limit to avoid huge payloads.
    return jsonify({"ok": True, "rows": filtered[:500], "total": len(filtered)})


@app.get("/uploads")
def uploads_list() -> object:
    """Return current uploaded files."""
    # Clear on refresh
    _purge_upload_dir()
    _reload_uploaded_rows()
    return jsonify({"ok": True, "uploads": _list_uploaded_files()})




@app.delete("/upload/<filename>")
def delete_upload(filename: str) -> object:
    """Delete an uploaded file and refresh cached rows."""
    """Delete an uploaded file and refresh cached rows."""
    target = UPLOAD_DIR / filename
    if not target.exists():
        return jsonify({"ok": False, "message": "File not found."}), 404

    try:
        target.unlink()
        _reload_uploaded_rows()
        return jsonify({"ok": True, "uploads": _list_uploaded_files()})
    except Exception as exc:  # pragma: no cover - defensive
        return jsonify({"ok": False, "message": str(exc)}), 500


@app.get("/predictions")
def predictions() -> object:
    """Return predictions for weak signals in next period using ARIMA."""
    if not UPLOADED_ROWS:
        return jsonify({"ok": False, "predictions": []})

    def normalize_param(val: str | None) -> str | None:
        if val is None:
            return None
        val = val.strip()
        if not val or val.lower() == "all":
            return None
        return val

    date = normalize_param(request.args.get("date"))
    store_id = normalize_param(request.args.get("store_id"))
    ap_number = normalize_param(request.args.get("ap_number"))

    # Filter the data
    filtered = UPLOADED_ROWS
    if date:
        filtered = [r for r in filtered if str(r.get("date", "")).strip() == date]
    if store_id:
        filtered = [r for r in filtered if str(r.get("store_id", "")).strip() == store_id]
    if ap_number:
        filtered = [r for r in filtered if str(r.get("ap_number", "")).strip() == ap_number]

    # Group by store_id, ap_number
    from collections import defaultdict
    groups = defaultdict(list)
    for r in filtered:
        key = (r.get("store_id"), r.get("ap_number"))
        if r.get("date") and r.get("signal_strength_dbm"):
            try:
                dt = pd.to_datetime(r["date"])
                signal = float(r["signal_strength_dbm"])
                groups[key].append((dt, signal))
            except:
                pass

    predictions_list = []
    for (store, ap), data in groups.items():
        if len(data) < 2:
            continue  # Need at least 2 points for ARIMA
        data.sort(key=lambda x: x[0])
        signals = [s for _, s in data]
        try:
            model = ARIMA(signals, order=(1, 1, 1))
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=1)[0]
            predicted_signal = round(forecast, 2)
            if predicted_signal < -70:  # Threshold for weak
                status = "Weak"
                predictions_list.append({
                    "store": store,
                    "ap": ap,
                    "predicted_signal": predicted_signal,
                    "status": status
                })
        except Exception:
            pass

    return jsonify({"ok": True, "predictions": predictions_list})


if __name__ == "__main__":
    # Run on localhost:5000 by default; set host to 0.0.0.0 for external access.
    app.run(host="0.0.0.0", port=5000, debug=True)

