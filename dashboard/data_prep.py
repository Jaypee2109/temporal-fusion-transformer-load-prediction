import pandas as pd
import holidays  # pip install holidays
import datetime as dt
from pathlib import Path

# Get the script directory for relative paths
SCRIPT_DIR = Path(__file__).resolve().parent

# -------------------------------------
# Dateien laden
# -------------------------------------
df_power = pd.read_csv(SCRIPT_DIR / "data" / "kWh_per_hour_node3.csv")
df_weather = pd.read_csv(SCRIPT_DIR / "data" / "wetterdaten_haßfurt.csv")

# Datetime Spalten vereinheitlichen
df_power["Date_Time"] = pd.to_datetime(df_power["Date_Time"])
df_weather["date_time"] = pd.to_datetime(df_weather["date_time"])

# nach Zeit sortieren (wichtig für Lag/Rolling)
df_power = df_power.sort_values("Date_Time")
df_weather = df_weather.sort_values("date_time")

# -------------------------------------
# Datensätze mergen → nur gemeinsame Zeitpunkte
# -------------------------------------
df = df_power.merge(df_weather, left_on="Date_Time", right_on="date_time", how="inner")

# -------------------------------------
# LAG-Spalten (verschobene Verbrauchswerte)
# -------------------------------------
df["lag_1h"] = df["kWh"].shift(1)
df["lag_24h"] = df["kWh"].shift(24)
df["lag_168h"] = df["kWh"].shift(168)

# -------------------------------------
# Rolling Means (gleitende Durchschnitte)
# -------------------------------------
df["roll_mean_3h"] = df["kWh"].rolling(window=3).mean().round(3)
df["roll_mean_6h"] = df["kWh"].rolling(window=6).mean().round(3)
df["roll_mean_24h"] = df["kWh"].rolling(window=24).mean().round(3)
df["roll_mean_168h"] = df["kWh"].rolling(window=168).mean().round(3)

# -------------------------------------
# Wochentag (Montag = 1 ... Sonntag = 7)
# -------------------------------------
df["Wochentag"] = df["Date_Time"].dt.weekday + 1

# -------------------------------------
# Tagtyp bestimmen
# 0 = Arbeitstag
# 1 = Wochenende
# 2 = Vorfeiertag
# 3 = Feiertag
# -------------------------------------

df["Datum"] = df["Date_Time"].dt.date

# Jahre im Datensatz bestimmen
min_year = df["Date_Time"].dt.year.min()
max_year = df["Date_Time"].dt.year.max()

years = list(range(min_year, max_year + 1))

# Deutsche Feiertage für Bayern im relevanten Zeitraum
german_holidays = holidays.Germany(subdiv="BY", years=years)

# Set der Feiertage (datetime.date)
holiday_dates = set(german_holidays.keys())

# Set der Vorfeiertage = Tag vor jedem Feiertag
preholiday_dates = {d - dt.timedelta(days=1) for d in holiday_dates}

# Flags setzen
df["is_holiday"] = df["Datum"].isin(holiday_dates)
df["is_preholiday"] = df["Datum"].isin(preholiday_dates)


def tagtyp(row):
    if row["is_holiday"]:
        return 3
    if row["is_preholiday"]:
        return 2
    if row["Date_Time"].weekday() >= 5:  # Samstag(5) Sonntag(6)
        return 1
    return 0


df["Tag_Typ"] = df.apply(tagtyp, axis=1)


# -------------------------------------
# Wetterlabel bestimmen
# Wetter = 2 → Schnee
# Wetter = 1 → Regen
# Wetter = 0 → trocken
# -------------------------------------
def weather_label(row):
    if row["snowfall (cm)"] > 0:
        return 2
    elif row["rain (mm)"] > 0:
        return 1
    else:
        return 0


df["Wetter"] = df.apply(weather_label, axis=1)

# -------------------------------------
# Endgültige Spalten auswählen
# -------------------------------------
df_final = df[
    [
        "Date_Time",
        "kWh",
        "lag_1h",
        "lag_24h",
        "lag_168h",
        "roll_mean_3h",
        "roll_mean_6h",
        "roll_mean_24h",
        "roll_mean_168h",
        "Wochentag",
        "Tag_Typ",
        "temperature_2m (°C)",
        "cloud_cover (%)",
        "wind_speed_100m (km/h)",
        "Wetter",
    ]
]

# -------------------------------------
# OPTIONAL: erste Zeilen entfernen,
# bei denen Lag/Rolling noch NaN ist
# -------------------------------------
df_final = df_final.dropna()

# -------------------------------------
# speichern
# -------------------------------------
df_final.to_csv(SCRIPT_DIR / "data" / "node3_with_weather.csv", index=False)

print("Fertig! Datensatz erstellt.")
