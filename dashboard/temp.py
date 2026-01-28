import pandas as pd

df = pd.read_csv("./dashboard/data/node3_with_weather.csv")

# Maske für Ausreißer
outlier_mask = df["kWh"] > 1000

# Mittelwert nur aus gültigen Werten berechnen
mean_kwh = df.loc[~outlier_mask, "kWh"].mean()

print(f"Ersetze {outlier_mask.sum()} Ausreißer mit Mittelwert = {mean_kwh:.2f}")

# Ausreißer durch Mittelwert ersetzen
df.loc[outlier_mask, "kWh"] = mean_kwh
df["roll_mean_3h"] = df["kWh"].rolling(window=3).mean().round(3)
df["roll_mean_6h"] = df["kWh"].rolling(window=6).mean().round(3)
df["roll_mean_24h"] = df["kWh"].rolling(window=24).mean().round(3)
df["roll_mean_168h"] = df["kWh"].rolling(window=168).mean().round(3)

# Optional: Index neu setzen (nicht mehr nötig, aber harmless)
df = df.reset_index(drop=True)

df.to_csv("./dashboard/data/node3_with_weather.csv", index=False)

print("Fertig! Ersetzte Ausreißer:", outlier_mask.sum())