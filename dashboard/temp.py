import pandas as pd

df = pd.read_csv("./data/node3_mit_wetter.csv")

# alle Zeilen entfernen, bei denen kWh > 10000 ist
df_clean = df[df["kWh"] <= 1000]

# optional: Index neu setzen
df_clean = df_clean.reset_index(drop=True)

df_clean.to_csv("./data/node3_mit_wetter_clean.csv", index=False)

print("Fertig! Entfernte Ausreißer:", len(df) - len(df_clean))