import os
import requests
from flask import session
from functools import wraps
from datetime import datetime, timedelta  # ✅ NEW
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression  # ✅ NEW

# ----------------------------
# Flask & DB setup
# ----------------------------
app = Flask(__name__)
app.secret_key = "super-secret-key"  # change if you want

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
db_path = os.path.join(BASE_DIR, "water.db")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + db_path
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ----------------------------
# Telegram Alert Config
# ----------------------------
# Either put your real values here, or set as environment variables
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "8338589351:AAHj9BTkARYQfAeaSMXv_HoKIXETL0O19Bo")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "5318792422")

# ----------------------------
# Simple Auth Config (Demo)
# ----------------------------
LOGIN_USERNAME = "admin"
LOGIN_PASSWORD = "admin123"

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        # ✅ DEMO LOGIN (for LinkedIn / Recruiters)
        if username == "demo" and password == "demo123":
            session["user"] = "demo"
            flash("Logged in as Demo User", "success")
            return redirect(url_for("index"))

        # ✅ ORIGINAL LOGIN (your actual credentials)
        if username == LOGIN_USERNAME and password == LOGIN_PASSWORD:
            session["user"] = username
            flash("Login successful!", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid username or password", "danger")

    return render_template("login.html")



def send_telegram_alert(message: str):
    """
    Send a text alert to a Telegram chat using a bot.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return  # config missing, skip

    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
        }
        resp = requests.post(url, data=payload, timeout=5)
        print("Telegram status:", resp.status_code, resp.text)
    except Exception as e:
        print("Error sending Telegram alert:", e)


# ----------------------------
# Database Models
# ----------------------------

class MeterReading(db.Model):
    __tablename__ = "meter_readings"

    id = db.Column(db.Integer, primary_key=True)
    flat_id = db.Column(db.String(50), nullable=False)
    timestamp = db.Column(db.DateTime, nullable=False)
    usage_liters = db.Column(db.Float, nullable=False)


class Anomaly(db.Model):
    __tablename__ = "anomalies"

    id = db.Column(db.Integer, primary_key=True)
    flat_id = db.Column(db.String(50), nullable=False)
    date = db.Column(db.Date, nullable=False)
    daily_usage = db.Column(db.Float, nullable=False)
    mean_usage = db.Column(db.Float, nullable=False)
    threshold = db.Column(db.Float, nullable=False)
    anomaly_type = db.Column(db.String(50), nullable=False)  # e.g. "ML_HIGH_DAILY_USAGE"


# ----------------------------
# CSV Ingestion
# ----------------------------

def import_csv_to_db(file_storage):
    """
    Expects CSV with columns (order can be anything):
    - timestamp
    - usage_liters
    - flat_id

    Example:
    timestamp,usage_liters,flat_id
    2025-12-01 08:00,120,A101
    """
    try:
        df = pd.read_csv(file_storage)

        required_cols = {"timestamp", "usage_liters", "flat_id"}
        if not required_cols.issubset(set(df.columns)):
            raise ValueError(f"CSV must contain columns: {required_cols}")

        # Convert types
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["usage_liters"] = df["usage_liters"].astype(float)
        df["flat_id"] = df["flat_id"].astype(str)

        # Clear old data so each upload is a fresh analysis
        MeterReading.query.delete()
        Anomaly.query.delete()
        db.session.commit()

        # Insert into DB
        for _, row in df.iterrows():
            mr = MeterReading(
                flat_id=row["flat_id"],
                timestamp=row["timestamp"].to_pydatetime(),
                usage_liters=row["usage_liters"],
            )
            db.session.add(mr)

        db.session.commit()

    except Exception as e:
        db.session.rollback()
        raise e


# ----------------------------
# ML-based Daily Anomaly Detection (HIGH usage only)
# ----------------------------

def run_anomaly_detection():
    """
    Detect daily-level water usage patterns.

    ✅ Stores ALL dates
    ✅ Labels each date as NORMAL or HIGH_WASTAGE
    ✅ Wastage is calculated only for HIGH_WASTAGE days
    """

    # Clear previous anomalies
    Anomaly.query.delete()
    db.session.commit()

    readings = MeterReading.query.all()
    if not readings:
        return []

    # Convert DB records to DataFrame
    data = [{
        "flat_id": r.flat_id,
        "timestamp": r.timestamp,
        "usage_liters": r.usage_liters
    } for r in readings]

    df = pd.DataFrame(data)
    df["date"] = df["timestamp"].dt.date

    records = []

    # Process each flat separately
    for flat_id, group in df.groupby("flat_id"):
        # Aggregate to daily usage
        daily = (
            group.groupby("date")["usage_liters"]
            .sum()
            .reset_index()
            .rename(columns={"usage_liters": "daily_usage"})
        )

        if len(daily) < 2:
            continue

        # Day-of-week feature
        daily["day_of_week"] = daily["date"].apply(lambda x: x.weekday())
        
        mean_usage = daily["daily_usage"].mean()
        std_usage = daily["daily_usage"].std()

        # Threshold
        if std_usage and std_usage > 0:
            high_threshold = mean_usage + 1.5 * std_usage
        else:
            high_threshold = mean_usage * 1.25

        # ML (optional – for classification support)
        features = daily[["daily_usage", "day_of_week"]]
        model = IsolationForest(
            n_estimators=100,
            contamination=0.2,
            random_state=42
        )
        daily["ml_flag"] = model.fit_predict(features)

        # ✅ STORE ALL DAYS
        for _, row in daily.iterrows():
            is_wastage = row["daily_usage"] > high_threshold

            anomaly = Anomaly(
                flat_id=flat_id,
                date=row["date"],
                daily_usage=row["daily_usage"],
                mean_usage=mean_usage,
                threshold=high_threshold,
                anomaly_type=(
                    "HIGH_WASTAGE" if is_wastage else "NORMAL_USAGE"
                ),
            )
            db.session.add(anomaly)
            records.append(anomaly)

            # 🔔 Send Telegram alert ONLY for HIGH_WASTAGE
            if is_wastage:
                extra = row["daily_usage"] - mean_usage
                alert_msg = (
                    f"🚰 High Water Wastage Detected!\n"
                    f"Flat: {flat_id}\n"
                    f"Date: {row['date']}\n"
                    f"Total Usage: {row['daily_usage']:.2f} L\n"
                    f"Normal Mean: {mean_usage:.2f} L\n"
                    f"Estimated Wastage: {extra:.2f} L"
                )
                send_telegram_alert(alert_msg)

    db.session.commit()
    return records


# ----------------------------
# Helper: Daily total usage for chart
# ----------------------------

def get_daily_total_usage():
    """
    Build data for chart:
    - Sum usage for all flats per day.
    """
    readings = MeterReading.query.all()
    if not readings:
        return [], []

    data = [
        {"timestamp": r.timestamp, "usage_liters": r.usage_liters}
        for r in readings
    ]
    df = pd.DataFrame(data)
    df["date"] = df["timestamp"].dt.date

    daily = (
        df.groupby("date")["usage_liters"]
        .sum()
        .reset_index()
        .sort_values("date")
    )

    labels = [d.strftime("%Y-%m-%d") for d in daily["date"]]
    values = daily["usage_liters"].tolist()
    return labels, values


# ----------------------------
# NEW Helper: 7-day forecast using Linear Regression
# ----------------------------

def get_daily_total_usage_with_forecast(forecast_days: int = 7):
    """
    Returns:
      - labels: historical dates (str)
      - values: historical usage
      - forecast_labels: next N dates
      - forecast_values: predicted usage for next N days
    """
    labels, values = get_daily_total_usage()

    # Not enough data -> no forecast
    if len(values) < 2 or len(labels) == 0:
        return labels, values, [], []

    # X = day index [0, 1, 2, ...]
    X = [[i] for i in range(len(values))]
    y = values

    model = LinearRegression()
    model.fit(X, y)

    # Future indices
    future_indices = list(range(len(values), len(values) + forecast_days))
    future_X = [[i] for i in future_indices]
    preds = model.predict(future_X)

    # Future dates: continue from last known date
    last_date = datetime.strptime(labels[-1], "%Y-%m-%d").date()
    future_dates = [last_date + timedelta(days=i) for i in range(1, forecast_days + 1)]

    forecast_labels = [d.strftime("%Y-%m-%d") for d in future_dates]
    forecast_values = [max(0.0, float(p)) for p in preds]  # no negative usage

    return labels, values, forecast_labels, forecast_values


# ----------------------------
# Routes
# ----------------------------

@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    """
    Home page:
    - POST: upload CSV, import data, run anomaly detection
    - GET: show dashboard with chart, anomalies, and wastage estimation + 7-day forecast
    """
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("Please select a CSV file.", "danger")
            return redirect(url_for("index"))

        try:
            import_csv_to_db(file)
            flash("Data uploaded successfully!", "success")
        except Exception as e:
            flash(f"Error importing CSV: {e}", "danger")
            return redirect(url_for("index"))

        anomalies = run_anomaly_detection()
        flash(f"Anomaly detection completed. Found {len(anomalies)} anomalies.", "info")

        return redirect(url_for("index"))

    # ---------- GET: build dashboard ----------
    chart_labels, chart_values, forecast_labels, forecast_values = get_daily_total_usage_with_forecast()

    anomalies = Anomaly.query.order_by(Anomaly.date.desc()).all()

    # ---- WASTAGE CALCULATIONS ----
    total_wasted = 0.0
    for a in anomalies:
        extra = (a.daily_usage or 0) - (a.mean_usage or 0)
        if extra > 0:
            total_wasted += extra

    anomaly_count = len(anomalies)
    avg_wasted = total_wasted / anomaly_count if anomaly_count > 0 else 0.0
    
    leaderboard = Gamification.query.order_by(Gamification.score.desc()).all()
    top_saver = leaderboard[0] if leaderboard else None
    run_gamification()   # 👈 REQUIRED

    #NEWS
    water_news = get_water_news()


    return render_template(
        "index.html",
        labels=chart_labels,
        values=chart_values,
        anomalies=anomalies,
        total_wasted=total_wasted,
        avg_wasted=avg_wasted,
        anomaly_count=anomaly_count,
        forecast_labels=forecast_labels,    # ✅ NEW
        forecast_values=forecast_values,
        leaderboard=leaderboard,
        top_saver=top_saver,
        water_news=water_news,

                          # ✅ NEW
    )


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


class Gamification(db.Model):
    __tablename__ = "gamification"

    id = db.Column(db.Integer, primary_key=True)
    flat_id = db.Column(db.String(50), nullable=False)
    month = db.Column(db.String(20), nullable=False)  # e.g. "2025-01"
    total_usage = db.Column(db.Float, nullable=False)
    anomaly_count = db.Column(db.Integer, nullable=False)
    total_wastage = db.Column(db.Float, nullable=False)
    score = db.Column(db.Float, nullable=False)
    badge = db.Column(db.String(20), nullable=False)


def assign_badge(score):
    if score >= 80:
        return "GREEN_CHAMPION"
    elif score >= 50:
        return "ECO_SAVER"
    else:
        return "NEEDS_IMPROVEMENT"


def run_gamification():
    Gamification.query.delete()
    db.session.commit()

    readings = MeterReading.query.all()
    anomalies = Anomaly.query.all()

    if not readings:
        return []

    df_r = pd.DataFrame([{
        "flat_id": r.flat_id,
        "timestamp": r.timestamp,
        "usage": r.usage_liters
    } for r in readings])

    df_r["month"] = df_r["timestamp"].dt.strftime("%Y-%m")

    df_a = pd.DataFrame([{
        "flat_id": a.flat_id,
        "date": a.date,
        "wastage": max(a.daily_usage - a.mean_usage, 0)
    } for a in anomalies])

    df_a["month"] = pd.to_datetime(df_a["date"]).dt.strftime("%Y-%m")

    results = []

    for flat, group in df_r.groupby("flat_id"):
        month = group["month"].iloc[0]
        total_usage = group["usage"].sum()

        flat_anoms = df_a[df_a["flat_id"] == flat]
        anomaly_count = len(flat_anoms)
        total_wastage = flat_anoms["wastage"].sum() if not flat_anoms.empty else 0

        score = (1000 / total_usage) - (anomaly_count * 10) - (total_wastage * 0.05)
        badge = assign_badge(score)

        g = Gamification(
            flat_id=flat,
            month=month,
            total_usage=total_usage,
            anomaly_count=anomaly_count,
            total_wastage=total_wastage,
            score=round(score, 2),
            badge=badge
        )
        db.session.add(g)
        results.append(g)

    db.session.commit()
    return results


def get_water_news():
    API_KEY = "13a112956d954eeaafe9f717e4bd4593"
    url = (
        "https://newsapi.org/v2/everything?"
        "q=water+wastage+OR+water+crisis+OR+drought"
        "&language=en"
        "&sortBy=publishedAt"
        f"&apiKey={API_KEY}"
    )

    try:
        response = requests.get(url, timeout=5)
        data = response.json()
        return data.get("articles", [])[:5]  # top 5 news
    except Exception:
        return []


# ----------------------------
# Run app
# ----------------------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
app.run(host="0.0.0.0", port=5000)